import os

import httpx
import pytest

from anki_ai_assistant.core import catalog as c
from anki_ai_assistant.core.config import ConfigError


def model(mid, kind="text", inputs=("text", "image"), **rates):
    return {"id": mid, "architecture": {"input_modalities": list(inputs), "output_modalities": [kind]},
            "endpoints": ["/api/v1/decisions" if kind == "decisions" else "/api/v1/chat/completions"],
            "supported_parameters": ["tools", "structured_outputs"] if kind == "text" else [],
            "pricing": {"prompt": "0", "completion": "0", **rates}}


def test_auto_uses_capabilities_and_exact_id(monkeypatch):
    models = c._index([model("new/vendor", "decisions"), model("perplexity/pplx-decider-fake"),
                       model("no-images", "decisions", ["text"]), model("wrong-api", "decisions")])
    models["wrong-api"]["endpoints"] = ["/api/alpha/extractions"]
    monkeypatch.setattr(c, "catalog", lambda: (models, False))
    assert c.validator_api(c.BASE + "/", "new/vendor") == "decisions"
    assert c.validator_api(c.BASE, "perplexity/pplx-decider-fake") == "chat"
    for mid in ("no-images", "wrong-api", "unknown"):
        with pytest.raises(ConfigError):
            c.validator_api(c.BASE, mid)


def test_override_and_local_servers_skip_lookup(monkeypatch):
    monkeypatch.setattr(c, "catalog", lambda: pytest.fail("Unexpected lookup"))
    assert c.validator_api(c.BASE, "unknown", "chat") == "chat"
    assert c.validator_api("http://proxy/v1", "custom", "decisions") == "decisions"
    assert c.validator_api("http://localhost:11434/v1", "local") == "chat"


def test_filter_by_price_role_and_mode():
    models = c._index([model("basic", inputs=["text"]), model("vision"), model("judge", "decisions"),
                       model("cheap", prompt="0.0000005", completion="0.000002"),
                       model("expensive", completion="0.00000201"), model("unknown", prompt="-1"),
                       model("extra", image="0.01"), model("invalid", prompt="NaN"), model("plain")])
    models["plain"]["supported_parameters"] = []
    assert [i for i, _ in c.suggestions(models, "validator", "auto", False)] == ["judge", "vision"]
    assert [i for i, _ in c.suggestions(models, "validator", "decisions", True)] == ["judge"]
    assert c.suggestions(models, "validator", "chat", True) == [
        ("vision", "Free · vision"), ("cheap", "$0.5 / $2 · cheap")]
    for role in ("manager", "searcher"):
        assert [i for i, _ in c.suggestions(models, role, "auto", False)] == ["basic", "vision"]


def test_cache_refresh_and_outage(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "CACHE", tmp_path / "catalog.json")
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        if len(calls) > 1:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json={"data": [model("vision")]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(c.httpx, "get", fetch)
    models, stale = c.catalog()
    assert not stale and "vision" in models
    assert c.catalog() == (models, False)
    assert len(calls) == 1
    assert c.catalog(refresh=True) == (models, True)
    os.utime(c.CACHE, (1, 1))
    assert c.catalog() == (models, True)
    assert len(calls) == 3
    c.CACHE.write_text("invalid")
    with pytest.raises(ConfigError, match="catalog unavailable"):
        c.catalog()
