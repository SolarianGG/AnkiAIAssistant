"""Run the configured assistant against a real Anki collection and a scripted HTTP provider."""

import json

import httpx
import pytest
from smolagents.memory import FinalAnswerStep

from anki_ai_assistant.anki_api.confirm import Decision
from anki_ai_assistant.anki_api.previews import note_ids_from_output
from anki_ai_assistant.anki_api.service import AnkiService
from anki_ai_assistant.anki_api.tools_destructive import destructive_tools
from anki_ai_assistant.anki_api.tools_read import read_tools
from anki_ai_assistant.anki_api.tools_write import write_tools
from anki_ai_assistant.core.agent import build_agent
from anki_ai_assistant.core.transcript import TOOL_ERROR_PREFIX, Transcript

from .provider import completion, offline_config


@pytest.fixture
def assistant(monkeypatch, tmp_path):
    requests = []
    replies = []

    def send(client, request, **kwargs):
        assert str(request.url) == "https://test.invalid/v1/chat/completions"
        requests.append(json.loads(request.content))
        return completion(request, replies.pop(0), len(requests))

    monkeypatch.setattr(httpx.Client, "send", send)
    config = offline_config()

    def run(service, task, calls, answer):
        replies.extend(calls)
        replies.append(("final_answer", {"answer": answer}))
        tools = read_tools(service) + write_tools(service, tmp_path) + destructive_tools(service)
        agent = build_agent(config, tools, tmp_path)
        transcript = Transcript()
        answers = []
        for event in agent.run(task, stream=True):
            if isinstance(event, FinalAnswerStep):
                answers.append(event.output)
            else:
                transcript.add_event(event)
        assert answers == [answer]
        assert not replies
        return transcript.entries, requests[-1]["messages"]

    return run


def test_add_notes_from_chat_and_undo_batch(assistant, col):
    backups = []
    service = AnkiService(lambda: col, backup=lambda collection: backups.append(collection.find_notes("")))
    notes = [{"Front": "der Baum", "Back": "tree"}, {"Front": "das Haus", "Back": "house"}]
    steps, messages = assistant(service, "Create German and add two nouns", [
        ("create_deck", {"name": "German"}),
        ("add_notes", {"deck": "German", "notes": notes, "tags": ["nouns"]}),
    ], "Added two nouns.")

    assert [step.name for step in steps] == ["create_deck", "add_notes"]
    ids = note_ids_from_output(steps[1].name, steps[1].observation)
    assert len(ids) == 2
    assert set(ids) == set(col.find_notes("deck:German tag:nouns"))
    assert [dict(col.get_note(nid).items()) for nid in ids] == notes
    assert len(col.find_cards("deck:German")) == 2
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["call_1", "call_2"]
    assert backups == [[]]
    col.undo()
    assert not col.find_notes("")
    assert col.decks.id_for_name("German") is not None


def test_correct_unknown_field_after_tool_error(assistant, col, service):
    steps, messages = assistant(service, "Add a Basic note for tree", [
        ("add_notes", {"deck": "Default", "notes": [{"Front": "der Baum", "Translation": "tree"}]}),
        ("add_notes", {"deck": "Default", "notes": [{"Front": "der Baum", "Back": "tree"}]}),
    ], "Added one note.")

    error, success = [m for m in messages if m["role"] == "tool"]
    assert error["content"].startswith(TOOL_ERROR_PREFIX)
    assert "Translation" in error["content"] and "Back" in error["content"]
    assert steps[0].observation == error["content"]
    nid, = col.find_notes("")
    assert note_ids_from_output("add_notes", success["content"]) == [nid]
    assert col.get_note(nid)["Back"] == "tree"


@pytest.mark.parametrize("approved", [False, True])
def test_delete_selected_notes_requires_confirmation(assistant, col, german, approved):
    plans = []
    changes = []

    def confirm(plan):
        plans.append(plan)
        return Decision(approved, "" if approved else "Keep the animals")

    service = AnkiService(lambda: col, confirm=confirm, on_changes=changes.append)
    before = set(col.find_notes(""))
    steps, messages = assistant(service, "Delete animal notes", [
        ("delete_notes", {"query": "tag:animals"}),
    ], "Deleted two notes." if approved else "Kept both notes.")

    assert [plan.kind for plan in plans] == ["delete_notes"]
    assert "der Hund" in plans[0].details and "die Katze" in plans[0].details
    result = json.loads(steps[0].observation)
    assert result["done"] is approved
    feedback, = [m for m in messages if m["role"] == "tool"]
    assert json.loads(feedback["content"]) == result
    if approved:
        assert len(changes) == 1
        assert set(col.find_notes("")) == before - {german["hund"], german["katze"]}
        col.undo()
    else:
        assert result["user_comment"] == "Keep the animals"
        assert not changes
    assert set(col.find_notes("")) == before
