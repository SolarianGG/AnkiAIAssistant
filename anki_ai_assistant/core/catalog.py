"""Public OpenRouter metadata shared by the settings dialog and image validator."""

import json
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import Lock

import httpx

from .config import ConfigError
from .logs import log

BASE = "https://openrouter.ai/api/v1"
CACHE = Path(__file__).resolve().parents[1] / "user_files" / "openrouter-models.json"
TTL = 24 * 3600
LOCK = Lock()
API_TYPES = {"auto": "Auto", "chat": "Chat Completions", "decisions": "Decisions"}


def is_openrouter(base: str) -> bool:
    return base.strip().rstrip("/").lower() == BASE


def _index(data):
    if not isinstance(data, list):
        raise ValueError("Invalid OpenRouter catalog")
    fields = ("id", "architecture", "pricing", "endpoints", "supported_parameters")
    models = {m["id"]: {key: m.get(key) for key in fields} for m in data
              if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]
              and isinstance(m.get("architecture"), dict) and isinstance(m.get("endpoints"), list)}
    if not models:
        raise ValueError("No models in OpenRouter catalog")
    return models


def catalog(refresh=False):
    """Return (models by id, stale). Never send credentials or user content."""
    with LOCK:
        cached = {}
        try:
            cached = _index(json.loads(CACHE.read_text(encoding="utf-8")))
            if not refresh and 0 <= time.time() - CACHE.stat().st_mtime < TTL:
                return cached, False
        except (OSError, ValueError):
            pass
        try:
            response = httpx.get(BASE + "/models?output_modalities=text,decisions", timeout=10)
            response.raise_for_status()
            models = _index(response.json()["data"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("OpenRouter catalog unavailable: %s", exc)
            if cached:
                return cached, True
            raise ConfigError("OpenRouter catalog unavailable. Retry or select an API type in Image check.") from exc
        try:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            temp = CACHE.with_suffix(".tmp")
            temp.write_text(json.dumps(list(models.values())), encoding="utf-8")
            temp.replace(CACHE)
        except OSError as exc:
            log.warning("Could not save OpenRouter catalog: %s", exc)
        return models, False


def _supports(model, mode):
    arch = model["architecture"]
    output, endpoint = ("decisions", "/decisions") if mode == "decisions" else ("text", "/chat/completions")
    return (output in (arch.get("output_modalities") or [])
            and "/api/v1" + endpoint in (model.get("endpoints") or []))


def compatible(model, role, mode="auto"):
    params = model.get("supported_parameters") or []
    if role != "validator":
        return _supports(model, "chat") and "tools" in params
    if "image" not in (model["architecture"].get("input_modalities") or []):
        return False
    return ((mode != "chat" and _supports(model, "decisions")) or
            (mode != "decisions" and _supports(model, "chat") and "structured_outputs" in params))


def validator_api(base, model_id, mode="auto"):
    if mode not in API_TYPES:
        raise ConfigError(f"Unknown image validator API type: {mode}")
    if mode != "auto":
        return mode
    if not is_openrouter(base):
        return "chat"
    models, stale = catalog()
    model = models.get(model_id)
    if not model:
        raise ConfigError(f"Unknown OpenRouter model '{model_id}'. Refresh the catalog or select an API type.")
    if "image" not in (model["architecture"].get("input_modalities") or []):
        raise ConfigError(f"OpenRouter does not list image input for '{model_id}'. Check Image check settings.")
    if stale:
        log.warning("Using stale OpenRouter metadata for %s", model_id)
    for api in ("decisions", "chat"):
        if _supports(model, api):
            return api
    raise ConfigError(f"Cannot determine the API for '{model_id}'. Select an API type in Image check.")


def prices(model):
    """USD per million tokens. Exclude unknown rates and additional mandatory charges."""
    pricing = model.get("pricing") or {}
    if not isinstance(pricing, dict):
        return None
    try:
        rates = [Decimal(str(pricing.get(k, 0))) for k in ("request", "image", "image_token", "internal_reasoning")]
        tokens = tuple(Decimal(str(pricing[k])) * 1_000_000 for k in ("prompt", "completion"))
        if all(v.is_finite() and v >= 0 for v in tokens) and not any(rates):
            return tokens
    except (InvalidOperation, KeyError, TypeError):
        pass
    return None


def suggestions(models, role, mode, include_paid):
    rows = []
    for mid, model in models.items():
        if not compatible(model, role, mode):
            continue
        cost = prices(model)
        if cost is None:
            continue
        prompt, completion = cost
        if not any(cost):
            label = "Free"
        elif include_paid and prompt <= Decimal("0.50") and completion <= 2:
            label = f"${prompt.normalize():f} / ${completion.normalize():f}"
        else:
            continue
        api = " · Decisions" if role == "validator" and _supports(model, "decisions") else ""
        rows.append((cost, mid, f"{label} · {mid}{api}"))
    return [(mid, label) for _, mid, label in sorted(rows)]
