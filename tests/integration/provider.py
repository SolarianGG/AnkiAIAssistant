"""OpenAI-compatible HTTP replies for offline tests."""

import json

import httpx

from anki_ai_assistant.core.config import load_config


def offline_config():
    config = load_config({"llm_max_retries": 0})
    config["providers"] = {"test": {"api_base": "https://test.invalid/v1", "api_key": "test"}}
    for name, role in config["roles"].items():
        role.update(provider="test", model=name, context_length=0)
    return config


def completion(request, reply, index):
    message = {"role": "assistant", "content": None}
    if isinstance(reply, str):
        message["content"] = reply
        reason = "stop"
    else:
        name, arguments = reply
        message["tool_calls"] = [{"id": f"call_{index}", "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(arguments)}}]
        reason = "tool_calls"
    return httpx.Response(200, request=request, json={
        "id": "test", "object": "chat.completion", "created": 1, "model": json.loads(request.content)["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    })
