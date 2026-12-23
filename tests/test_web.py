"""Web tools without the network: the services' answers are faked."""

import json
import os
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from smolagents.models import get_tool_json_schema

from anki_ai_assistant.web import net, page
from anki_ai_assistant.web.dictionary import (COMMONS_API, DictionaryLookupTool, compact_entry, kaikki_url,
                                              resolve_audio, resolve_language)
from anki_ai_assistant.web.media import prepare_image
from anki_ai_assistant.web.net import NotFound, WebCache
from anki_ai_assistant.web.page import WebFetchTool, html_to_text
from anki_ai_assistant.web.search import TAVILY_API, TavilyImageSearchTool, WebImageSearchTool
from anki_ai_assistant.web.tools import web_tools

HUND = {
    "word": "Hund", "pos": "noun", "lang": "German",
    "head_templates": [{"name": "de-noun", "expansion": "Hund m (strong, genitive Hundes, plural Hunde)"}],
    "sounds": [{"ipa": "/hʊnt/"}, {"rhymes": "-ʊnt"},
               {"audio": "De-Hund.ogg", "ogg_url": "https://x/De-Hund.ogg", "mp3_url": "https://x/De-Hund.ogg.mp3"},
               {"audio": "De-at-Hund.ogg", "tags": ["Austria"], "ogg_url": "https://x/De-at-Hund.ogg"}],
    "forms": [{"form": "Hundes", "tags": ["genitive"]}, {"form": "Hunde", "tags": ["plural"]},
              {"form": "Hünde", "tags": ["error-unknown-tag", "plural"]},
              {"form": "de-ndecl", "source": "declension", "tags": ["table-tags"]},
              {"form": "Hunde", "tags": ["plural"]}],
    "senses": [{"glosses": ["dog, hound"], "tags": ["masculine", "strong"]},
               {"glosses": ["scoundrel"], "tags": ["derogatory", "masculine", "strong"],
                "examples": [{"text": "ein gemeiner Hund", "translation": "a mean dog"}]}],
}

TATOEBA = {"data": [
    {"text": "Ich will Hunde.", "translations": [{"lang": "fra", "text": "Je veux des chiens."},
                                                 {"lang": "eng", "text": "I want dogs.", "is_direct": True}]},
    {"text": "Unapproved Hund.", "is_unapproved": True, "translations": [{"lang": "eng", "text": "x"}]},
    {"text": "Hunde rennen schnell.", "translations": [{"lang": "rus", "text": "Собаки бегают быстро."}]},
]}


class FakeCache(WebCache):
    """Answers by URL; anything else is a 404."""

    def __init__(self, answers: dict):
        super().__init__(None)
        self.answers = answers
        self.requests = []

    def get_text(self, url, params=None, timeout=None):
        self.requests.append((url, params))
        if url not in self.answers:
            raise NotFound(url)
        answer = self.answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


def test_web_tools_are_valid_smolagents_tools():
    for tool in web_tools(WebCache(None)):
        assert tool.risk == "read"
        assert get_tool_json_schema(tool)["function"]["name"] == tool.name


def test_resolve_language():
    assert resolve_language("de") == ("German", "deu")
    assert resolve_language("german") == ("German", "deu")
    assert resolve_language("rus") == ("Russian", "rus")
    assert resolve_language("Norwegian") == ("Norwegian Bokmål", "nob")
    assert resolve_language("old english") == ("Old english", None)


def test_kaikki_url():
    assert kaikki_url("Hund", "German") == "https://kaikki.org/dictionary/German/meaning/H/Hu/Hund.jsonl"
    assert kaikki_url("a", "English").endswith("/English/meaning/a/a/a.jsonl")
    assert "/%D1%81/%D1%81%D0%BE/" in kaikki_url("собака", "Russian")


def test_compact_entry():
    entry = compact_entry(HUND)
    assert entry["head"] == "Hund m (strong, genitive Hundes, plural Hunde)"
    assert entry["ipa"] == ["/hʊnt/"]
    # No table headers, no duplicates; the 'error' tag is dropped
    assert entry["forms"] == ["Hundes (genitive)", "Hunde (plural)", "Hünde (plural)"]
    # Tags every sense has are grammar; the others label the sense
    assert entry["senses"] == ["dog, hound", "(derogatory) scoundrel — e.g. ein gemeiner Hund (a mean dog)"]
    assert entry["audio"] == [
        {"url": "https://x/De-Hund.ogg.mp3", "filename": "De-Hund.mp3", "file": "De-Hund.ogg"},
        {"url": "https://x/De-at-Hund.ogg", "filename": "De-at-Hund.ogg", "file": "De-at-Hund.ogg", "accent": "Austria"}]


def test_resolve_audio_takes_the_urls_commons_gives():
    commons = {"query": {
        "redirects": [{"from": "File:De-at-Hund.ogg", "to": "File:De-at-Hund2.ogg"}],
        "pages": {"1": {"title": "File:De-Hund.ogg", "videoinfo": [{"url": "https://u/De-Hund.ogg?utm=1"}]},
                  "2": {"title": "File:De-at-Hund2.ogg", "videoinfo": [{
                      "url": "https://u/De-at-Hund2.ogg",
                      "derivatives": [{"type": "audio/ogg", "src": "https://u/t.ogg"},
                                      {"type": "audio/mpeg", "src": "https://u/De-at-Hund2.ogg.mp3"}]}]}}}}
    entries = [compact_entry(HUND)]
    resolve_audio(FakeCache({COMMONS_API: commons}), entries)
    # The guessed mp3 does not exist: the original ogg; the renamed file: its mp3 version
    assert entries[0]["audio"] == [
        {"url": "https://u/De-Hund.ogg", "filename": "De-Hund.ogg"},
        {"url": "https://u/De-at-Hund2.ogg.mp3", "filename": "De-at-Hund2.mp3", "accent": "Austria"}]

    entries = [compact_entry(HUND)]
    resolve_audio(FakeCache({}), entries)  # Commons does not answer: the guesses stay
    assert [a["url"] for a in entries[0]["audio"]] == ["https://x/De-Hund.ogg.mp3", "https://x/De-at-Hund.ogg"]


def test_dictionary_lookup_tries_the_capitalized_word_and_adds_examples():
    cache = FakeCache({kaikki_url("Hund", "German"): json.dumps(HUND) + "\n",
                       "https://api.tatoeba.org/unstable/sentences": TATOEBA})
    result = json.loads(DictionaryLookupTool(cache)(word="hund", language="de"))
    assert result["word"] == "Hund" and result["entries"][0]["pos"] == "noun"
    assert result["examples"] == [{"text": "Ich will Hunde.", "translation": "I want dogs."}]
    assert cache.requests[-1][1]["q"] == "Hund" and cache.requests[-1][1]["trans:lang"] == "eng"

    result = json.loads(DictionaryLookupTool(cache)(word="Hund", language="German", translation_language="ru"))
    assert result["examples"] == [{"text": "Hunde rennen schnell.", "translation": "Собаки бегают быстро."}]


def test_dictionary_lookup_reports_a_missing_word_and_a_failed_tatoeba():
    cache = FakeCache({"https://api.tatoeba.org/unstable/sentences": RuntimeError("503")})
    result = json.loads(DictionaryLookupTool(cache)(word="Hundx", language="German"))
    assert result["entries"] == [] and "do not make the entry up" in result["note"]
    assert "503" in result["examples_error"]


@pytest.mark.parametrize(
    ("word", "language", "local_url", "local_file"),
    [
        ("piłka", "Polish", "https://kaikki.org/plwiktionary/j%C4%99zyk%20polski/meaning/p/pi/pi%C5%82ka.jsonl",
         "Pl-piłka.ogg"),
        ("Hund", "German", "https://kaikki.org/dewiktionary/Deutsch/meaning/H/Hu/Hund.jsonl", "De-Hund2.ogg"),
    ],
)
def test_dictionary_lookup_prefers_the_words_own_edition(word, language, local_url, local_file):
    source = {"word": word, "pos": "noun", "sounds": [{"ipa": "test"}], "senses": [{"glosses": ["test meaning"]}]}
    if language == "German":
        source["sounds"] += HUND["sounds"]
    url = f"https://audio.example/{local_file}"
    local = {"word": word, "sounds": [{"audio": local_file, "ogg_url": url}]}
    commons = {"query": {"pages": {"1": {"title": f"File:{local_file}", "videoinfo": [{"url": url}]}}}}
    cache = FakeCache({kaikki_url(word, language): source, local_url: local, COMMONS_API: commons})

    result = json.loads(DictionaryLookupTool(cache)(word=word, language=language, translation_language=language))

    assert result["entries"][0]["senses"] == ["test meaning"]
    assert result["entries"][0]["audio"] == [{"url": url, "filename": local_file}]


def test_dictionary_lookup_falls_back_when_local_edition_has_no_available_file():
    local_url = "https://kaikki.org/dewiktionary/Deutsch/meaning/H/Hu/Hund.jsonl"

    class MissingLocalRecording(FakeCache):
        def get_text(self, url, params=None, timeout=None):
            if url == COMMONS_API and params["titles"] == "File:missing.ogg":
                return json.dumps({"query": {"pages": {"-1": {"missing": ""}}}})
            return super().get_text(url, params, timeout)

    cache = MissingLocalRecording({
        kaikki_url("Hund", "German"): HUND,
        local_url: {"sounds": [{"audio": "missing.ogg", "ogg_url": "https://audio.example/missing.ogg"}]},
    })
    result = json.loads(DictionaryLookupTool(cache)(word="Hund", language="de", translation_language="de"))
    assert result["entries"][0]["audio"][0]["filename"] == "De-Hund.mp3"


def test_web_cache_keeps_answers_and_404s(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, timeout=None, params=None, **kwargs):
        calls.append(url)
        if url.endswith("missing"):
            raise NotFound(url)
        return b'{"ok": 1}'

    monkeypatch.setattr(net, "fetch", fake_fetch)
    cache = WebCache(tmp_path)
    assert cache.get_json("https://x/a", {"q": "1"}) == {"ok": 1}
    assert cache.get_json("https://x/a", {"q": "1"}) == {"ok": 1}
    assert len(calls) == 1
    cache.get_json("https://x/a", {"q": "2"})
    assert len(calls) == 2
    for _ in range(2):
        with pytest.raises(NotFound):
            cache.get_text("https://x/missing")
    assert len(calls) == 3

    old = time.time() - 30 * 24 * 3600
    for file in tmp_path.iterdir():
        os.utime(file, (old, old))
    cache.get_json("https://x/a", {"q": "1"})
    assert len(calls) == 4


def test_html_to_text():
    title, text = html_to_text(
        "<html><head><title>Hund</title><style>p{}</style></head><body>"
        "<nav>Menu</nav><div class='vector-menu-content'><div><ul><li>Deutsch</li></ul></div><p>Lang</p></div>"
        "<div role='navigation'>Jump</div><ul><li></li></ul>"
        "<h2>Noun</h2><p>Der  Hund&nbsp;bellt.<br>Laut.</p><ul><li>dog</li></ul>"
        "<script>alert(1)</script></body></html>")
    assert title == "Hund"
    assert text == "## Noun\nDer Hund bellt.\nLaut.\n- dog"


def test_web_fetch_reads_a_long_page_in_parts(monkeypatch):
    calls = []

    def fake_fetch(url, **kwargs):
        calls.append(url)
        return ("<title>T</title><p>" + "a" * 7000 + "</p>").encode()

    monkeypatch.setattr(page, "fetch", fake_fetch)
    tool = WebFetchTool()
    first = tool(url="https://example.org")
    assert first.startswith("Title: T\nCharacters 0-6000 of 7000. Call web_fetch again with start=6000")
    second = tool(url="https://example.org", start=6000)
    assert "Characters 6000-7000 of 7000." in second and "start=" not in second
    assert len(calls) == 1
    with pytest.raises(ValueError):
        tool(url="file:///c:/secret.txt")


def image_bytes(size, mode="RGB", fmt="PNG") -> bytes:
    out = BytesIO()
    Image.new(mode, size, (200, 100, 50, 128) if mode == "RGBA" else (200, 100, 50)).save(out, fmt)
    return out.getvalue()


def test_prepare_image_shrinks_big_images():
    data, name = prepare_image(image_bytes((2000, 1000)), "hund.png")
    assert name == "hund.jpg"
    assert Image.open(BytesIO(data)).size == (800, 400)

    data, name = prepare_image(image_bytes((1600, 1600), "RGBA"), "logo.webp")
    image = Image.open(BytesIO(data))
    assert name == "logo.png" and image.size == (800, 800) and image.mode == "RGBA"


def test_prepare_image_keeps_small_images_and_rejects_pages():
    small = image_bytes((300, 200), fmt="JPEG")
    assert prepare_image(small, "a.jpg") == (small, "a.jpg")
    assert prepare_image(small, "a.png") == (small, "a.jpg")
    with pytest.raises(ValueError, match="web page"):
        prepare_image(b"<!DOCTYPE html><html>Forbidden</html>", "a.jpg")
    with pytest.raises(ValueError, match="not an image"):
        prepare_image(b"\x00\x01garbage", "a.jpg")


WIKIPEDIA = {"query": {"pages": {
    "2": {"index": 2, "title": "Apple Inc.", "thumbnail": {"source": "https://t/960px-Apple_logo.svg.png?utm_source=x"},
          "original": {"source": "https://o/Apple_logo.svg?utm_source=x"}},
    "1": {"index": 1, "title": "Apple", "thumbnail": {"source": "https://t/960px-Pink_lady.jpg?utm_source=x"},
          "original": {"source": "https://o/Pink_lady.jpg"}},
}}}
COMMONS = {"query": {"pages": {"5": {"index": 1, "title": "File:Red Apple.jpg",
                                     "imageinfo": [{"thumburl": "https://t/800px-Red_Apple.jpg?utm=1"}]}}}}


def test_image_search_falls_back_to_wikimedia():
    cache = FakeCache({"https://en.wikipedia.org/w/api.php": WIKIPEDIA, "https://commons.wikimedia.org/w/api.php": COMMONS})

    class DownOpenSERP:
        def mega_image(self, **kwargs):
            raise ConnectionError("refused")

    results = WebImageSearchTool(cache, DownOpenSERP())(query="apple")
    # Sorted by search rank, SVG logos skipped, tracking parameters dropped
    assert results == [
        {"title": "Wikipedia article 'Apple'", "image_url": "https://t/960px-Pink_lady.jpg", "thumbnail_url": None},
        {"title": "Red Apple", "image_url": "https://t/800px-Red_Apple.jpg", "thumbnail_url": None},
    ]


def test_image_search_uses_openserp_when_it_answers():
    hit = SimpleNamespace(title="Dog", image=SimpleNamespace(url="https://i/dog.jpg", thumbnail=""))

    class OpenSERP:
        def mega_image(self, **kwargs):
            return SimpleNamespace(results=[hit])

    results = WebImageSearchTool(FakeCache({}), OpenSERP())(query="dog")
    assert results == [{"title": "Dog", "image_url": "https://i/dog.jpg", "thumbnail_url": None}]


def test_tavily_image_search_returns_cached_download_candidates(tmp_path, monkeypatch):
    import httpx

    requests = []

    def post(url, **kwargs):
        requests.append((url, kwargs))
        return httpx.Response(200, request=httpx.Request("POST", url), json={"images": [
            {"url": "https://i/dog.jpg?token=demo", "description": "A dog on grass"},
            {"url": "https://i/dog.jpg?token=demo"},
            {"url": "file:///dog.jpg"},
            "https://i/puppy.jpg",
        ]})

    monkeypatch.setattr(httpx, "post", post)
    tool = TavilyImageSearchTool(WebCache(tmp_path), "test-key")
    expected = [
        {"title": "A dog on grass", "image_url": "https://i/dog.jpg?token=demo", "thumbnail_url": None},
        {"title": "Tavily image", "image_url": "https://i/puppy.jpg", "thumbnail_url": None},
    ]
    assert tool(query="dog", limit=2) == expected
    assert tool(query="dog", limit=2) == expected
    [(url, options)] = requests
    assert url == TAVILY_API
    assert options["headers"]["Authorization"] == "Bearer test-key"
    assert options["json"]["include_images"] and options["json"]["include_image_descriptions"]


def test_fetch_asks_a_busy_server_again(monkeypatch):
    import httpx

    answers = [429, 429, 200]
    sleeps = []

    def fake_fetch_once(url, timeout, params, max_bytes):
        status = answers.pop(0)
        if status != 200:
            response = httpx.Response(status, headers={"Retry-After": "120"}, request=httpx.Request("GET", url))
            raise httpx.HTTPStatusError("busy", request=response.request, response=response)
        return b"ok"

    monkeypatch.setattr(net, "_fetch_once", fake_fetch_once)
    monkeypatch.setattr(net.time, "sleep", sleeps.append)
    assert net.fetch("https://x/a.mp3") == b"ok"
    assert sleeps == [net.MAX_RETRY_DELAY, net.MAX_RETRY_DELAY]

    answers[:] = [503, 503, 503]
    with pytest.raises(RuntimeError, match="busy"):
        net.fetch("https://x/a.mp3")


def test_searcher_final_answer_ignores_none_written_as_text():
    from anki_ai_assistant.web.images import SearcherFinalAnswerTool

    tool = SearcherFinalAnswerTool()
    assert tool(word="dog", image_url="u", image_path="p.jpg", error="None") == {
        "word": "dog", "image_url": "u", "image_path": "p.jpg"}
    assert tool(word="dog", image_path="null", error="no image") == {"word": "dog", "error": "no image"}


@pytest.mark.parametrize("model_id, probability", [
    ("perplexity/pplx-decider-v1.3:free", 0.5),
    ("perplexity/pplx-decider-flash-v1.3:free", 0.29),
    ("~perplexity/pplx-decider-latest:free", True),
    ("perplexity/pplx-decider-v1.3:free", None),
    ("perplexity/pplx-decider-v1.3:free", 1.1),
])
def test_decider_image_validator(tmp_path, model_id, probability, monkeypatch):
    import base64
    import httpx
    from anki_ai_assistant.core import catalog
    from anki_ai_assistant.core.models import build_model
    from anki_ai_assistant.web.images import make_image_validator

    metadata = {"architecture": {"input_modalities": ["image"], "output_modalities": ["decisions"]},
                "endpoints": ["/api/v1/decisions"]}
    monkeypatch.setattr(catalog, "catalog", lambda: ({model_id: metadata}, False))
    requests = []

    def respond(request):
        requests.append(request)
        body = json.loads(request.content)
        assert str(request.url) == "https://openrouter.ai/api/v1/decisions"
        assert request.headers["authorization"] == "Bearer test"
        assert body["model"] == model_id
        assert "messages" not in body and "reasoning_effort" not in body
        url = body["state"][0]["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert Image.open(BytesIO(base64.b64decode(url.split(",")[1]))).size == (512, 256)
        assert "Hund (dog)" in body["questions"]["match"]["instructions"]
        assert all(q["type"] == "noul" for q in body["questions"].values())
        answers = {key: {"type": "noul", "noul": 1} for key in ("match", "typical", "simple")}
        answers["match"]["noul"] = probability
        return httpx.Response(200, json={"answers": answers})

    model = build_model({
        "roles": {"validator": {"provider": "openrouter", "model": model_id, "reasoning_effort": "none"}},
        "providers": {"openrouter": {"api_base": "https://openrouter.ai/api/v1", "api_key": "test"}},
        "llm_timeout": 5, "llm_max_retries": 0,
    }, "validator")
    path = tmp_path / "dog.png"
    Image.new("RGB", (1024, 512)).save(path)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model.client = model.client.with_options(http_client=client)
        validate = make_image_validator(model, tmp_path)
        args = ({"word": "dog", "image_path": str(path)}, None, SimpleNamespace(manager_task="Hund (dog)"))
        if probability == 0.5:
            assert validate(*args)
        elif probability == 0.29:
            with pytest.raises(ValueError, match="match=0.290.*Unmet criteria"):
                validate(*args)
        else:
            with pytest.raises(RuntimeError, match="no valid probability"):
                validate(*args)
    assert len(requests) == 1


def test_image_validator_wants_a_real_download_and_a_real_try(tmp_path):
    from types import SimpleNamespace

    import pytest
    from smolagents.memory import ToolCall

    from anki_ai_assistant.web.images import make_image_validator

    validate = make_image_validator(model=None, download_dir=tmp_path)

    def memory(*names):
        return SimpleNamespace(steps=[SimpleNamespace(tool_calls=[ToolCall(name=n, arguments={}, id=n)]) for n in names])

    # An invented path, not one download_file returned
    with pytest.raises(ValueError, match="not a downloaded file"):
        validate({"word": "dog", "image_url": "u", "image_path": "/tmp/NationalGeographic_2733106.jpg"},
                 memory("web_image_search", "download_file"))
    # Giving up before any download
    with pytest.raises(ValueError, match="Do not give up"):
        validate({"word": "dog", "error": "The image download failed"}, memory("web_image_search"))
    assert validate({"word": "dog", "error": "403"}, memory("web_image_search", "download_file"))
    assert validate({"word": "dog", "error": "nothing found"}, memory(*["web_image_search"] * 3))

    validate_with_tavily = make_image_validator(model=None, download_dir=tmp_path, tavily_enabled=True)
    failure = {"word": "dog", "error": "nothing usable"}
    with pytest.raises(ValueError, match="Try tavily_image_search"):
        validate_with_tavily(failure, memory("web_image_search", "download_file"))
    assert validate_with_tavily(failure, memory("web_image_search", "tavily_image_search"))


def test_searcher_out_of_steps_reports_its_real_errors():
    """After max_steps the model's own words were a call written as text; the manager needs the reasons."""
    import threading
    from types import SimpleNamespace

    from anki_ai_assistant.web.images import DictManagedAgent

    class Fake(DictManagedAgent):
        def __init__(self):
            self._call_lock = threading.Lock()
            self.reset_limits()
            self._pending = None
            self.name = "image_searcher"
            self.prompt_templates = {"managed_agent": {"task": "{{task}}"}}
            self.memory = SimpleNamespace(steps=[SimpleNamespace(error="403 Forbidden for car.jpg"),
                                                 SimpleNamespace(error=None),
                                                 SimpleNamespace(error="Image validator rejected red_car.jpg: a toy"),
                                                 SimpleNamespace(error="Reached max steps.")])

        def run(self, task, **kwargs):
            return '(I used the tool download_file with {"url": "https://x/car.jpg"}.)'

    answer = Fake()("voiture (car)")
    assert answer["word"] == "voiture (car)" and "used all its steps" in answer["error"]
    assert "403 Forbidden" in answer["error"] and "a toy" in answer["error"] and "I used the tool" not in answer["error"]


def test_image_search_limits_per_word_and_request(monkeypatch, tmp_path):
    from anki_ai_assistant.web import images

    agent = images.build_image_searcher(SimpleNamespace(model_id="m"), None, tmp_path, WebCache(None), 12, -1)
    calls = []
    monkeypatch.setattr(agent, "_search", lambda task: calls.append(task) or {"error": "No match"})
    now = 0
    monkeypatch.setattr(images, "monotonic", lambda: now)
    assert not agent("zachowanie", meaning="behavior").get("skipped")
    assert agent(" ZACHOWANIE ", meaning="conduct")["skipped"]
    assert agent("zachowanie (manners)")["skipped"]
    assert len(calls) == 2
    agent.reset_limits()
    assert not agent("zachowanie").get("skipped")
    now = 60
    assert agent("zachowanie")["skipped"]
    assert not agent("Hund").get("skipped")
    assert len(calls) == 4


def test_image_timeout_returns_before_blocked_call(monkeypatch, tmp_path):
    from threading import Event
    from anki_ai_assistant.web import images

    agent = images.build_image_searcher(SimpleNamespace(model_id="m"), None, tmp_path, WebCache(None), 12, -1)
    release = Event()
    monkeypatch.setattr(images, "WORD_TIMEOUT", 0.1)
    monkeypatch.setattr(agent, "_search", lambda task: release.wait(5) or {"error": "late"})
    try:
        start = time.monotonic()
        assert agent("zachowanie")["skipped"]
        assert agent.interrupt_switch
        assert time.monotonic() - start < 2
    finally:
        release.set()
        agent._pending.result(timeout=2)


def test_search_cooldowns(monkeypatch):
    from unittest.mock import Mock
    import httpx
    from anki_ai_assistant.web import search

    now = 0
    monkeypatch.setattr(search, "monotonic", lambda: now)
    monkeypatch.setattr(search, "wikimedia_images", lambda *args: ["fallback"])
    client = Mock()
    client.mega_image.side_effect = httpx.ConnectError("offline")
    images = WebImageSearchTool(WebCache(None), client)
    pages = search.OpenSERPWebPageSearchTool(client, images.cooldown)
    assert images(query="a") == images(query="b") == ["fallback"]
    assert "unavailable" in pages(query="c")
    client.mega_image.assert_called_once()
    client.mega_search.assert_not_called()
    post = Mock(return_value=httpx.Response(403, request=httpx.Request("POST", TAVILY_API)))
    monkeypatch.setattr(httpx, "post", post)
    tavily = TavilyImageSearchTool(WebCache(None), "test")
    with pytest.raises(RuntimeError, match="403"):
        tavily(query="a")
    assert tavily(query="b") == []
    post.assert_called_once()
    now = 300
    assert images(query="c") == ["fallback"]
    with pytest.raises(RuntimeError, match="403"):
        tavily(query="c")
    assert post.call_count == client.mega_image.call_count == 2


def test_searcher_steps_and_validator_verdicts_are_logged(tmp_path):
    """The manager's log shows only the image_searcher call: its own steps and the verdicts go to the log too."""
    import logging

    from smolagents.memory import ActionStep, ToolCall
    from smolagents.monitoring import Timing

    from anki_ai_assistant.core.logs import log, log_step
    from anki_ai_assistant.web.images import build_image_searcher, make_image_validator

    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    log.addHandler(handler)
    old_level = log.level
    log.setLevel(logging.INFO)
    try:
        searcher = build_image_searcher(model=SimpleNamespace(model_id="m"), validator_model=None,
                                        download_dir=tmp_path, cache=WebCache(None), max_steps=3, verbosity_level=-1)
        step = ActionStep(step_number=2, timing=Timing(start_time=0, end_time=1),
                          tool_calls=[ToolCall(name="web_image_search", arguments={"query": "dog"}, id="1")])
        searcher.step_callbacks.callback(step, agent=searcher)
        assert records[-1].startswith("image_searcher step 2") and "web_image_search" in records[-1]
        log_step(step)
        assert records[-1].startswith("step 2")

        path = tmp_path / "dog.jpg"
        Image.new("RGB", (8, 8)).save(path)
        model = SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(
            content='{"verdict": "NO", "reason": "a cat"}'))
        validate = make_image_validator(model=model, download_dir=tmp_path)
        with pytest.raises(ValueError, match="a cat"):
            validate({"word": "dog", "image_path": str(path)}, SimpleNamespace(steps=[]),
                     agent=SimpleNamespace(manager_task="Hund (dog)"))
        assert "validator NO for 'Hund (dog)'" in records[-1] and "a cat" in records[-1]
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)


def test_openserp_failure_is_logged_before_the_wikimedia_fallback():
    import logging

    from anki_ai_assistant.core.logs import log

    class DownSERP:
        def mega_image(self, **kwargs):
            raise ConnectionError("connection refused")

    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    log.addHandler(handler)
    old_level = log.level
    log.setLevel(logging.INFO)
    try:
        # The fake Wikimedia knows no URL: the fallback ran
        with pytest.raises(NotFound):
            WebImageSearchTool(FakeCache({}), DownSERP()).forward("dog")
    finally:
        log.removeHandler(handler)
        log.setLevel(old_level)
    assert any("OpenSERP image search failed for 'dog'" in r and "connection refused" in r for r in records)
