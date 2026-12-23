"""Exercise the real manager, image searcher, validators and media imports without network access."""

import ast
import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from anki_ai_assistant.anki_api.tools_write import write_tools
from anki_ai_assistant.core.agent import build_agent
from anki_ai_assistant.web.dictionary import kaikki_url
from anki_ai_assistant.web.search import COMMONS_API, WIKIPEDIA_API

from .provider import completion, offline_config

TASK = "Hund (dog)"
FILES = "https://files.invalid/"
AUDIO = FILES + "resolved.mp3"
AUDIO_BYTES = b"ID3 test fixture"


def candidate(folder, name):
    url = FILES + name
    return [
        ("web_image_search", {"query": name.removesuffix(".png")}),
        ("download_file", {"url": url, "filename": name}),
        ("final_answer", {"word": "Hund", "image_url": url, "image_path": str(folder / name)}),
    ]


def web_response(url, failure):
    if str(url) == AUDIO:
        return httpx.Response(200, content=AUDIO_BYTES)
    if url.host == "files.invalid":
        if failure == "403":
            return httpx.Response(403)
        if failure == "corrupt":
            return httpx.Response(200, content=b"broken PNG")
        buffer = BytesIO()
        color = "red" if url.path == "/cat.png" else "blue"
        Image.new("RGB", (640, 320), color).save(buffer, format="PNG")
        return httpx.Response(200, content=buffer.getvalue())
    if str(url) == kaikki_url("Hund", "German"):
        return httpx.Response(200, json={"word": "Hund", "pos": "noun", "sounds": [
            {"audio": "De-Hund.ogg", "ogg_url": FILES + "guess.ogg"}]})
    if url.host == "kaikki.org":
        return httpx.Response(404)
    if url.host == "api.tatoeba.org":
        return httpx.Response(200, json={"data": []})
    if str(url).split("?")[0] == WIKIPEDIA_API:
        query = url.params["gsrsearch"]
        page = {"title": query, "thumbnail": {"source": FILES + query + ".png"}}
        return httpx.Response(200, json={"query": {"pages": {} if failure == "empty" else {"1": page}}})
    if str(url).split("?")[0] == COMMONS_API:
        if url.params["prop"] == "videoinfo":
            info = {"url": FILES + "original.ogg", "derivatives": [{"type": "audio/mpeg", "src": AUDIO}]}
            page = {"title": "File:De-Hund.ogg", "videoinfo": [info]}
            return httpx.Response(200, json={"query": {"pages": {"1": page}}})
        return httpx.Response(200, json={})
    pytest.fail(f"Unexpected request: {url}")


@pytest.fixture
def media_agent(monkeypatch, tmp_path, service):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def build(search, manager=(), api="chat", failure=None, max_steps=8):
        scripts = {"searcher": list(search), "manager": list(manager)}
        history = {"manager": [], "searcher": [], "validator": []}

        def send(client, request, **kwargs):
            if request.method == "GET":
                response = web_response(request.url, failure)
                response.request = request
                return response
            body = json.loads(request.content)
            role = body["model"]
            history[role].append(body)
            if role != "validator":
                if not scripts[role]:
                    pytest.fail(f"Unexpected extra {role} step: {body['messages'][-1]}")
                reply = scripts[role].pop(0)
                if callable(reply):
                    reply = reply(outputs(body))
                return completion(request, reply, len(history[role]))
            if failure == "unavailable":
                return httpx.Response(503, request=request, json={"error": {"message": "validator offline"}})
            if api == "decisions":
                assert request.url.path == "/v1/decisions"
                parts = body["state"]
            else:
                assert request.url.path == "/v1/chat/completions"
                parts = body["messages"][-1]["content"]
            assert TASK in request.content.decode()
            data = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
            with Image.open(BytesIO(base64.b64decode(data.split(",")[1]))) as image:
                assert image.size == (512, 256)
                red, _, blue = image.convert("RGB").getpixel((0, 0))
            accepted = blue > red
            if api == "decisions":
                scores = {"match": 0.9 if accepted else 0.1, "simple": 1, "typical": 1}
                return httpx.Response(200, request=request, json={"answers": {
                    k: {"type": "noul", "noul": v} for k, v in scores.items()}})
            verdict = {"verdict": "YES" if accepted else "NO", "reason": "dog" if accepted else "a cat"}
            return completion(request, json.dumps(verdict), 1)

        monkeypatch.setattr(httpx.Client, "send", send)
        config = offline_config()
        config["roles"]["validator"]["api_type"] = api
        config["roles"]["searcher"]["max_steps"] = max_steps
        agent = build_agent(config, write_tools(service, tmp_path), tmp_path)
        return agent, history

    return build


def outputs(body):
    return [m["content"] for m in body["messages"] if m["role"] == "tool"]


@pytest.mark.parametrize("api", ["chat", "decisions"])
@pytest.mark.parametrize("retry", [False, True], ids=["first_match", "reject_then_retry"])
def test_card_with_verified_image_and_pronunciation(media_agent, col, tmp_path, api, retry):
    search = candidate(tmp_path, "cat.png") if retry else []
    search.extend(candidate(tmp_path, "dog.png"))

    def store_image(results):
        # Managed agent results use Python's str(dict) in the tool history.
        return "store_media", {"source": ast.literal_eval(results[0])["image_path"]}

    def store_audio(results):
        recording = json.loads(results[1])["entries"][0]["audio"][0]
        return "store_media", {"source": recording["url"], "filename": recording["filename"]}

    def add_card(results):
        picture, audio = [json.loads(value)["html"] for value in results[-2:]]
        note = {"Front": "der Hund", "Back": f"dog {picture} {audio}"}
        return "add_notes", {"deck": "Default", "notes": [note]}

    agent, history = media_agent(search, [
        ("image_searcher", {"word": "Hund", "meaning": "dog"}),
        ("dictionary_lookup", {"word": "Hund", "language": "de"}),
        store_image,
        store_audio,
        add_card,
        ("final_answer", {"answer": "Added Hund."}),
    ], api)
    assert agent.run("Add Hund with a picture and pronunciation") == "Added Hund."
    assert len(history["validator"]) == (2 if retry else 1)
    if retry:
        reason = "a cat" if api == "chat" else "match=0.100"
        assert reason in json.dumps(history["searcher"][3]["messages"])
    assert FILES + "dog.png" in outputs(history["searcher"][-2])[-1]
    found, dictionary, picture, audio, added = outputs(history["manager"][-1])
    assert "dog.png" in found and "cat.png" not in found
    assert json.loads(dictionary)["entries"][0]["audio"] == [{"url": AUDIO, "filename": "De-Hund.mp3"}]
    nid, = col.find_notes("")
    assert json.loads(added)["added"][0]["id"] == nid
    stored = col.get_note(nid)
    assert stored["Front"] == "der Hund"
    assert stored["Back"] == f"dog {json.loads(picture)['html']} {json.loads(audio)['html']}"
    assert len(stored.cards()) == 1
    media = Path(col.media.dir())
    audio_name = json.loads(audio)["filename"]
    assert f"[sound:{audio_name}]" in stored["Back"]
    assert (media / audio_name).read_bytes() == AUDIO_BYTES
    assert (media / "dog.png").read_bytes() == (tmp_path / "dog.png").read_bytes()
    assert not col.media.have("cat.png")


@pytest.mark.parametrize("failure, reason", [
    ("403", "403"), ("corrupt", "Cannot open image"), ("unavailable", "validator offline"),
])
def test_searcher_reports_failure_at_step_limit(media_agent, tmp_path, failure, reason):
    calls = candidate(tmp_path, "dog.png")
    if failure == "403":
        calls.pop()
    agent, history = media_agent([*calls, "No image"], failure=failure, max_steps=len(calls))
    result = agent.managed_agents["image_searcher"](task=TASK)
    assert "used all its steps" in result["error"]
    assert reason in result["error"]
    assert not result.get("image_path")
    assert len(history["validator"]) == int(failure == "unavailable")


def test_empty_search_requires_alternative_queries(media_agent):
    calls = [("web_image_search", {"query": q}) for q in ("dog", "Hund", "domestic dog")]
    stop = ("final_answer", {"word": "Hund", "error": "No candidates"})
    agent, history = media_agent([calls[0], stop, *calls[1:], stop], failure="empty")
    result = agent.managed_agents["image_searcher"](task=TASK)
    assert "Do not give up yet" in json.dumps(history["searcher"][2]["messages"])
    assert result == stop[1]
    assert not history["validator"]
