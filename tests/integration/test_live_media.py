"""Opt-in external checks. Only a fixed vocabulary task is sent to providers."""

import json
import os
from pathlib import Path

import pytest
from PIL import Image
from smolagents import LogLevel

from anki_ai_assistant.anki_api.tools_write import StoreMediaTool
from anki_ai_assistant.core.config import load_config
from anki_ai_assistant.core.models import build_model
from anki_ai_assistant.web.dictionary import DictionaryLookupTool
from anki_ai_assistant.web.images import build_image_searcher
from anki_ai_assistant.web.net import WebCache


@pytest.fixture(autouse=True)
def live_only(pytestconfig):
    if not pytestconfig.getoption("--live-media"):
        pytest.skip("External services require --live-media")


def test_live_pronunciation(service, col, tmp_path):
    lookup = DictionaryLookupTool(WebCache(None))
    result = json.loads(lookup(word="Hund", language="de"))
    recordings = [audio for entry in result["entries"] for audio in entry.get("audio", [])]
    assert recordings, "No pronunciation found for Hund"
    audio = recordings[0]
    store = StoreMediaTool(service, tmp_path)
    stored = json.loads(store(source=audio["url"], filename=audio["filename"]))
    name = stored["filename"]
    assert stored["html"] == f"[sound:{name}]"
    assert (Path(col.media.dir()) / name).stat().st_size == stored["bytes"] > 0


@pytest.mark.parametrize("api, variable", [
    ("chat", "ANKI_TEST_VISION_MODEL"),
    ("decisions", "ANKI_TEST_DECIDER_MODEL"),
])
def test_live_image_search(service, col, tmp_path, api, variable):
    for key in ("OPENROUTER_API_KEY", "ANKI_TEST_SEARCH_MODEL", variable):
        if not os.getenv(key):
            pytest.skip(f"Set {key} to enable this live check")
    config = load_config({"llm_max_retries": 0, "llm_timeout": 45})
    config["roles"]["searcher"] = {"provider": "openrouter", "model": os.environ["ANKI_TEST_SEARCH_MODEL"]}
    config["roles"]["validator"] = {"provider": "openrouter", "model": os.environ[variable], "api_type": api}
    searcher = build_image_searcher(
        build_model(config, "searcher"), build_model(config, "validator"),
        tmp_path, WebCache(None), max_steps=8, verbosity_level=LogLevel.OFF,
    )
    result = searcher(task="Hund (dog)")
    assert result.get("image_path"), result
    assert Path(result["image_path"]).resolve().is_relative_to(tmp_path)
    stored = json.loads(StoreMediaTool(service, tmp_path)(source=result["image_path"]))
    with Image.open(Path(col.media.dir()) / stored["filename"]) as image:
        image.verify()
