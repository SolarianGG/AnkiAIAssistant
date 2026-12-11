"""Opt-in Langfuse observability shared by Anki and the development CLI."""

import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import lru_cache

from .logs import log, short

_client = ContextVar("ankiadder_langfuse", default=None)
_capture = ContextVar("ankiadder_langfuse_capture", default=False)


@lru_cache(maxsize=8)
def _configured_client(public_key=None, secret_key=None, base_url=None):
    if not (public_key or os.getenv("LANGFUSE_PUBLIC_KEY")) or not (
            secret_key or os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import Langfuse, get_client

        if public_key is not None:
            return Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url)
        return get_client()
    except Exception:
        log.warning("Could not initialize Langfuse telemetry")
        return None


def capture_content():
    return _client.get() is not None and _capture.get()


def payload(value):
    """Keep collection content out of traces unless explicitly enabled."""
    if value is not None and capture_content():
        return short(value)
    return None


@contextmanager
def observation(name, as_type="span", **attributes):
    client = _client.get()
    with ExitStack() as stack:
        span = None
        if client is not None:
            try:
                # Close normally to keep automatic exception messages out of telemetry.
                active = ExitStack()
                span = active.enter_context(client.start_as_current_observation(
                    name=name, as_type=as_type, **attributes))
                stack.callback(_close_observation, active)
            except Exception:
                log.warning("Could not start Langfuse observation")
        try:
            yield span
        except Exception as error:
            update(span, level="ERROR", status_message=type(error).__name__)
            raise


def _close_observation(active):
    try:
        active.close()
    except Exception:
        log.warning("Could not close Langfuse observation")


def update(span, **attributes):
    if span is not None:
        try:
            span.update(**attributes)
        except Exception:
            log.warning("Could not update Langfuse observation")


def score(span, name, passed):
    if span is not None:
        try:
            span.score(name=name, value=int(passed), data_type="BOOLEAN")
        except Exception:
            log.warning("Could not record Langfuse score")


@contextmanager
def trace_request(task, source, *, settings=None, **metadata):
    settings = settings or {}
    public_key = settings.get("public_key")
    secret_key = settings.get("secret_key")
    base_url = settings.get("base_url")
    if public_key and secret_key and base_url:
        client = _configured_client(public_key, secret_key, base_url)
        capture = bool(settings.get("capture_content"))
    else:
        client = _configured_client()
        capture = os.getenv("ANKI_LANGFUSE_CAPTURE_CONTENT") == "1"
    token = _client.set(client)
    capture_token = _capture.set(capture)
    try:
        with observation("anki.request", input=payload(task), metadata={"source": source, **metadata}) as span:
            yield span
    finally:
        _capture.reset(capture_token)
        _client.reset(token)


def finish_request(span, outcome, answer=None, **metadata):
    update(span, output=payload(answer) if answer is not None else None,
           metadata={"outcome": outcome, **metadata},
           level={"completed": "DEFAULT", "stopped": "WARNING", "max_steps": "WARNING"}.get(outcome, "ERROR"),
           status_message=outcome)


def flush():
    client = _configured_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            log.warning("Could not flush Langfuse telemetry")
