import json
import uuid

import pytest

from smolagents import LogLevel
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole

from anki_ai_assistant.anki_api.tools_read import read_tools
from anki_ai_assistant.anki_api.tools_write import write_tools
from anki_ai_assistant.core.agent import AssistantAgent
from anki_ai_assistant.core.checks import (EMPTY_ANSWER_MESSAGE, NO_CHANGES_MESSAGE, check_answer_has_text,
                                           check_changes_made)
from anki_ai_assistant.core.models import AssistantModel


class ScriptedModel(AssistantModel):
    """Answers with the given replies in turn: a tool call (name, arguments) or plain text."""

    def __init__(self, replies):
        super().__init__(model_id="test", api_base="http://localhost:1/v1", api_key="test")
        self.replies = list(replies)
        self.prompts = []

    def generate(self, messages, *args, **kwargs):
        self.prompts.append(json.dumps([m.dict() if hasattr(m, "dict") else m for m in messages], default=str))
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return ChatMessage(role=MessageRole.ASSISTANT, content=reply)
        name, arguments = reply
        return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[ChatMessageToolCall(
            id=str(uuid.uuid4()), type="function",
            function=ChatMessageToolCallFunction(name=name, arguments=arguments))])


def make_agent(service, tmp_path, replies):
    model = ScriptedModel(replies)
    agent = AssistantAgent(model=model, tools=read_tools(service) + write_tools(service, tmp_path),
                             final_answer_checks=[check_answer_has_text, check_changes_made], max_steps=8, verbosity_level=LogLevel.OFF)
    return agent, model


def test_claimed_change_without_a_write_goes_back_to_the_model(col, service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("list_decks", {}),
        "I added a test card to the deck Default.",
        ("add_notes", {"deck": "Default", "notes": [{"Front": "test", "Back": "card"}]}),
        ("final_answer", {"answer": "Added a test card to Default."}),
    ])
    assert agent.run("Add a test card") == "Added a test card to Default."
    assert NO_CHANGES_MESSAGE in model.prompts[2]
    assert len(col.find_notes("")) == 1


def test_answer_without_changes_is_accepted_when_repeated(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("list_decks", {}),
        ("final_answer", {"answer": "You have one deck: Default."}),
        ("final_answer", {"answer": "You have one deck: Default."}),
    ])
    assert agent.run("What decks do I have?") == "You have one deck: Default."
    assert not model.replies


def test_answer_after_a_write_is_accepted_at_once(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("create_deck", {"name": "German"}),
        ("final_answer", {"answer": "Created the deck German."}),
    ])
    assert agent.run("Create the deck German") == "Created the deck German."
    assert not model.replies


def test_each_request_of_a_dialog_is_checked_on_its_own(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("create_deck", {"name": "German"}),
        ("final_answer", {"answer": "Created the deck German."}),
        "Added a card to German.",
        ("final_answer", {"answer": "Nothing was added yet."}),
    ])
    agent.run("Create the deck German")
    # The write of the first request does not count for the second one
    assert agent.run("Now add a card to it", reset=False) == "Nothing was added yet."
    assert NO_CHANGES_MESSAGE in model.prompts[3]


def test_the_check_is_shown_in_the_chat_as_a_note_not_an_error(service, tmp_path):
    from smolagents.memory import ActionStep

    from anki_ai_assistant.core.transcript import describe_error

    agent, _ = make_agent(service, tmp_path, ["Done.", ("final_answer", {"answer": "Done."})])
    agent.run("Hi")
    errors = [step for step in agent.memory.steps if isinstance(step, ActionStep) and step.error]
    assert describe_error(errors[0]).startswith("↩ The collection was not changed")


def test_extra_arguments_are_removed_before_reading_decks(col, service, tmp_path):
    col.decks.id("01. Rzeczowniki")
    agent, model = make_agent(service, tmp_path, [
        ("list_decks", {"deck": "01. Rzeczowniki"}),
        ("final_answer", {"answer": "Found."}),
        ("final_answer", {"answer": "Found."}),
    ])
    assert agent.run("Find the deck") == "Found."
    assert '"arguments": {}' in model.prompts[1]
    assert "01. Rzeczowniki" in model.prompts[1] and "Error:" not in model.prompts[1]


def test_changing_invalid_arguments_cannot_bypass_limit(col, service, tmp_path):
    from anki_ai_assistant.core.agent import RepeatedCallError

    agent, _ = make_agent(service, tmp_path, [
        ("create_deck", {"name": "German", key: "x"}) for key in ("limit", "dummy", "blank")
    ])
    with pytest.raises(RepeatedCallError, match="invalid arguments for create_deck 3 times"):
        agent.run("Create a deck")
    assert col.decks.id_for_name("German") is None


def test_success_resets_validation_failures(service, tmp_path):
    invalid = ("search_notes", {"wrong": "x"})
    done = ("final_answer", {"answer": "Done."})
    agent, _ = make_agent(service, tmp_path, [
        invalid, invalid, ("search_notes", {"query": ""}), invalid, done, done,
    ])
    assert agent.run("Search") == "Done."


def test_a_wrong_call_stays_next_to_its_error_with_the_valid_arguments(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("search_notes", {"deck": "German"}),
        ("search_notes", {"query": "deck:German"}),
        ("final_answer", {"answer": "One deck."}),
        ("final_answer", {"answer": "One deck."}),
    ])
    assert agent.run("What decks?") == "One deck."
    prompt = model.prompts[1]
    assert '"arguments": {"deck": "German"}' in prompt and "search_notes takes only these arguments" in prompt


def test_the_history_goes_to_the_api_as_native_tool_calls(service, tmp_path):
    """Calls written as "Calling tools: [...]" text taught models to write calls as text; native calls do not."""
    agent, model = make_agent(service, tmp_path, [
        ("list_decks", {}), ("search_notes", {"query": "deck:German"}), ("final_answer", {"answer": "One deck."}),
        ("final_answer", {"answer": "One deck."})])
    agent.run("What decks?")
    tools = list(agent.tools.values())
    history = agent.write_memory_to_messages()
    for messages in (history[:2], history):
        request = model._prepare_completion_kwargs(messages=messages, tools_to_call_from=tools)
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in request["tools"]}
        assert schemas["list_decks"]["properties"] == {}
        assert all(schema["additionalProperties"] is False for schema in schemas.values())
    api = request["messages"]
    assert "Calling tools" not in json.dumps(api, default=str)
    roles = [m["role"] for m in api]
    assert roles[:2] == ["system", "user"] and roles[2:6] == ["assistant", "tool", "assistant", "tool"]
    assert "Calling tools" not in json.dumps(api[:6], default=str)
    call = api[2]["tool_calls"][0]
    assert call["function"] == {"name": "list_decks", "arguments": "{}"} and api[3]["tool_call_id"] == call["id"]

    # Without tools (the last answer after max_steps) the calls are plain prose
    plain = AssistantModel._prepare_completion_kwargs(model, messages=agent.write_memory_to_messages())["messages"]
    assert all(m["role"] in ("system", "user", "assistant") and "tool_calls" not in m for m in plain)


def test_the_same_failing_call_stops_the_request(service, tmp_path):
    from anki_ai_assistant.core.agent import RepeatedCallError

    agent, _ = make_agent(service, tmp_path, [("add_notes", {"deck": "Nope", "notes": [{"Front": "x"}]})] * 3)
    with pytest.raises(RepeatedCallError, match="same failing call of add_notes 3 times"):
        agent.run("Add a card")


def test_a_failed_write_does_not_count_as_a_change(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("add_notes", {"deck": "No such deck", "notes": [{"Front": "a", "Back": "b"}]}),
        ("final_answer", {"answer": "Added the card."}),
        ("final_answer", {"answer": "Could not add: no such deck."}),
    ])
    assert agent.run("Add a card") == "Could not add: no such deck."
    assert "No deck named" in model.prompts[1]
    assert NO_CHANGES_MESSAGE in model.prompts[2]


@pytest.mark.parametrize("answer", ["", "  ", "</tool_call>", "s</tool_call>", "<|tool_calls_end|>", "<function=x>", "."])
def test_answers_without_text_are_detected(answer):
    from anki_ai_assistant.core.models import is_empty_reply

    assert is_empty_reply(answer)


@pytest.mark.parametrize("answer", ["完了しました。", "OK", "Added 3 cards.", "Done </tool_call>", "Use <b>bold</b>"])
def test_real_answers_pass(answer):
    from anki_ai_assistant.core.models import is_empty_reply

    assert not is_empty_reply(answer)


def test_markup_answer_after_a_write_goes_back_to_the_model(service, tmp_path):
    agent, model = make_agent(service, tmp_path, [
        ("create_deck", {"name": "German"}),
        ("final_answer", {"answer": "s</tool_call>"}),
        ("final_answer", {"answer": "Created the deck German."}),
    ])
    assert agent.run("Create the deck German") == "Created the deck German."
    assert EMPTY_ANSWER_MESSAGE in model.prompts[2]


def test_the_same_result_again_is_pointed_out_then_stops_the_request(service, tmp_path):
    from anki_ai_assistant.core.agent import REPEAT_NOTE, RepeatedCallError

    agent, model = make_agent(service, tmp_path, [("search_notes", {"query": "deck:Nope"})] * 4)
    with pytest.raises(RepeatedCallError, match="same call of search_notes 4 times with the same result"):
        agent.run("Find my notes")
    assert REPEAT_NOTE.strip()[:40] in model.prompts[2] and REPEAT_NOTE.strip()[:40] not in model.prompts[1]
