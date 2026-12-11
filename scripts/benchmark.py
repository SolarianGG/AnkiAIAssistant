"""Compare saved model profiles on a synthetic Anki collection."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from anki.collection import Collection
from dotenv import load_dotenv

from anki_ai_assistant.anki_api.service import AnkiService
from anki_ai_assistant.anki_api.tools_destructive import destructive_tools
from anki_ai_assistant.anki_api.tools_read import read_tools
from anki_ai_assistant.anki_api.tools_write import write_tools
from anki_ai_assistant.core.agent import build_agent
from anki_ai_assistant.core.config import load_config, profile_choices, profile_label, with_profile
from anki_ai_assistant.core.telemetry import finish_request, flush, score, trace_request
from main import ROOT, user_config

SCENARIO = "create-basic-note"
DECK = "Benchmark German"
FRONT, BACK, TAG = "der Hund", "the dog", "benchmark"
TASK = (
    f"In the existing deck '{DECK}', add exactly one Basic note with Front '{FRONT}', "
    f"Back '{BACK}' and tag '{TAG}'. Use the fields exactly as given. "
    "Do not add media or change anything else."
)


def expected_note(col):
    note_ids = col.find_notes("")
    if len(note_ids) != 1:
        return False
    note = col.get_note(note_ids[0])
    cards = note.cards()
    return (
        note.note_type()["name"] == "Basic"
        and note["Front"] == FRONT
        and note["Back"] == BACK
        and note.tags == [TAG]
        and len(cards) == 1
        and cards[0].did == col.decks.id_for_name(DECK)
        and {deck.name for deck in col.decks.all_names_and_ids()} == {"Default", DECK}
    )


def run_case(config, profile, trial):
    with TemporaryDirectory(prefix="ankiadder-benchmark-") as directory:
        root = Path(directory)
        downloads = root / "downloads"
        downloads.mkdir()
        col = Collection(str(root / "benchmark.anki2"))
        try:
            col.decks.id(DECK)
            service = AnkiService(lambda: col)
            tools = read_tools(service) + write_tools(service, downloads) + destructive_tools(service)
            with trace_request(TASK, "benchmark", scenario=SCENARIO, profile=profile, trial=trial) as trace:
                start = perf_counter()
                error_type = None
                try:
                    agent = build_agent(config, tools, downloads, cache_dir=root / "cache")
                    result = agent.run(TASK, return_full_result=True)
                    outcome = "completed" if result.state == "success" else "max_steps"
                    finish_request(trace, outcome, result.output)
                except Exception as error:
                    outcome = "failed"
                    error_type = type(error).__name__
                    finish_request(trace, outcome, error_type=error_type)
                seconds = round(perf_counter() - start, 3)
                passed = expected_note(col)
                score(trace, "expected_note_created", passed)
                return {"scenario": SCENARIO, "profile": profile, "trial": trial,
                        "outcome": outcome, "error_type": error_type, "passed": passed, "seconds": seconds,
                        "trace_id": trace.trace_id if trace is not None else None}
        finally:
            col.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="append", help="Saved profile name, repeat to compare profiles")
    parser.add_argument("--repeat", type=int, default=1, help="Number of trials per profile")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    load_dotenv(ROOT / ".env")
    config = load_config(user_config())
    profiles = {profile_label(choice): choice for choice in profile_choices(config)}
    names = args.profile or [next(iter(profiles))]
    for name in names:
        if name not in profiles:
            parser.error(f"unknown profile {name!r}; available: {', '.join(profiles)}")
    try:
        failed = False
        for name in names:
            selected = with_profile(config, profiles[name])
            for trial in range(1, args.repeat + 1):
                result = run_case(selected, name, trial)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                failed |= not result["passed"] or result["outcome"] != "completed"
        return int(failed)
    finally:
        flush()


if __name__ == "__main__":
    raise SystemExit(main())
