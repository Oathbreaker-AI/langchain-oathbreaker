"""What a request looks like after it is shaped for Oathbreaker's API."""

from __future__ import annotations

import json
import warnings
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai.chat_models.base import _convert_message_to_dict
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_oathbreaker import OathbreakerWarning, UnsupportedByOathbreaker
from langchain_oathbreaker._requests import (
    ALLOWED_FIELDS,
    response_format_for,
    shape_messages,
    shape_payload,
)
from tests.unit_tests.mock_api import REQUEST_FIELDS, check

MODEL = "oathbreaker-glm-5.3"


def shape(messages: list[BaseMessage] | None = None, **fields: Any) -> dict[str, Any]:
    """Shape a request the way `ChatOathbreaker` does, from LangChain messages."""
    messages = messages or [HumanMessage("hi")]
    payload = {
        "model": MODEL,
        "messages": [_convert_message_to_dict(m) for m in messages],
        **fields,
    }
    return shape_payload(payload, messages)


def body(shaped: dict[str, Any]) -> dict[str, Any]:
    """The JSON body the OpenAI SDK sends for these arguments."""
    sent = {
        k: v
        for k, v in shaped.items()
        if k not in ("extra_headers", "extra_query", "extra_body", "timeout")
    }
    return {**sent, **shaped.get("extra_body", {})}


def quiet(**fields: Any) -> dict[str, Any]:
    """Shape a request and fail if doing so warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return shape(**fields)


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def test_the_package_and_the_stand_in_agree_on_the_request_fields() -> None:
    assert ALLOWED_FIELDS == REQUEST_FIELDS


def test_a_plain_request_is_left_alone() -> None:
    shaped = quiet(
        max_tokens=256, temperature=0.2, top_p=0.9, reasoning_effort="high", stream=False
    )
    assert shaped == {
        "model": MODEL,
        "max_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.9,
        "reasoning_effort": "high",
        "stream": False,
        "messages": [{"role": "user", "content": "hi"}],
    }
    check(body(shaped))


def test_fields_that_cannot_change_the_answer_are_left_out_quietly() -> None:
    shaped = quiet(
        user="u1",
        metadata={"a": "b"},
        store=True,
        service_tier="auto",
        prompt_cache_key="k",
        safety_identifier="s",
        n=1,
        stop=["x"],
        logprobs=False,
    )
    assert set(shaped) == {"model", "messages"}


def test_fields_the_api_does_not_take_are_left_out_with_a_warning() -> None:
    with pytest.warns(OathbreakerWarning, match="`frequency_penalty`, `seed`"):
        shaped = shape(seed=7, frequency_penalty=0.5)
    assert set(shaped) == {"model", "messages"}
    check(body(shaped))


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 2},
        {"logprobs": True},
        {"top_logprobs": 3},
        {"functions": [{"name": "f"}]},
        {"function_call": "auto"},
    ],
)
def test_settings_that_would_change_the_shape_of_the_answer_are_refused(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(UnsupportedByOathbreaker):
        shape(**fields)


def test_unset_values_are_not_sent() -> None:
    assert set(quiet(temperature=None, max_tokens=None, tools=None)) == {"model", "messages"}


def test_options_for_the_http_call_are_kept() -> None:
    shaped = quiet(extra_headers={"X-Trace": "1"}, extra_query={"a": "b"}, timeout=30)
    assert shaped["extra_headers"] == {"X-Trace": "1"}
    assert shaped["extra_query"] == {"a": "b"}
    assert shaped["timeout"] == 30


def test_extra_body_is_held_to_the_same_fields() -> None:
    with pytest.warns(OathbreakerWarning, match="`min_p`"):
        shaped = shape(extra_body={"min_p": 0.1, "top_p": 0.5})
    assert shaped["top_p"] == 0.5
    assert "extra_body" not in shaped
    check(body(shaped))


def test_a_field_set_twice_keeps_the_direct_value() -> None:
    assert quiet(top_p=0.9, extra_body={"top_p": 0.5})["top_p"] == 0.9


def test_two_output_budgets_become_the_smaller_one() -> None:
    shaped = quiet(max_tokens=500, max_completion_tokens=100)
    assert shaped["max_tokens"] == 100
    assert "max_completion_tokens" not in shaped
    check(body(shaped))


def test_one_output_budget_is_sent_under_its_own_name() -> None:
    assert quiet(max_completion_tokens=100)["max_completion_tokens"] == 100


def test_the_responses_style_reasoning_setting_becomes_reasoning_effort() -> None:
    assert quiet(reasoning={"effort": "max"})["reasoning_effort"] == "max"
    assert quiet(reasoning={"effort": "max"}, reasoning_effort="low")["reasoning_effort"] == "low"


def test_stream_options_go_only_with_a_stream() -> None:
    assert "stream_options" not in quiet(stream=False, stream_options={"include_usage": True})
    assert quiet(stream=True, stream_options={"include_usage": True})["stream_options"] == {
        "include_usage": True
    }


# Messages


def test_names_on_messages_are_not_sent() -> None:
    shaped = quiet(
        messages=[SystemMessage("be brief", name="sys"), HumanMessage("hi", name="alice")]
    )
    assert shaped["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]


def test_a_developer_message_is_sent_as_a_system_message() -> None:
    message = SystemMessage("be brief", additional_kwargs={"__openai_role__": "developer"})
    assert quiet(messages=[message, HumanMessage("hi")])["messages"][0] == {
        "role": "system",
        "content": "be brief",
    }


def test_text_parts_are_joined() -> None:
    message = HumanMessage(
        [{"type": "text", "text": "one "}, "two ", {"type": "text", "text": "three"}]
    )
    assert quiet(messages=[message])["messages"] == [{"role": "user", "content": "one two three"}]


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "image", "url": "https://example.com/cat.png"},
        {"type": "file", "file": {"file_id": "f1"}},
    ],
)
def test_content_that_is_not_text_is_refused(part: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="text only"):
        shape(messages=[HumanMessage([{"type": "text", "text": "what is this?"}, part])])


@pytest.mark.parametrize(
    "message",
    [FunctionMessage(content="3", name="add"), ChatMessage(content="x", role="critic")],
)
def test_roles_the_api_does_not_have_are_refused(message: BaseMessage) -> None:
    with pytest.raises(UnsupportedByOathbreaker):
        shape(messages=[HumanMessage("hi"), message])


def test_the_functions_format_in_a_history_is_refused() -> None:
    old = AIMessage("", additional_kwargs={"function_call": {"name": "add", "arguments": "{}"}})
    with pytest.raises(UnsupportedByOathbreaker, match="functions"):
        shape(messages=[HumanMessage("hi"), old])


def _tool_turn(reasoning: str | None = "Thinking.", call_id: str = "call_1") -> list[BaseMessage]:
    extra = {"reasoning_content": reasoning} if reasoning else {}
    return [
        HumanMessage("weather?"),
        AIMessage(
            "",
            tool_calls=[{"name": "get_weather", "args": {"city": "Lisbon"}, "id": call_id}],
            additional_kwargs=extra,
        ),
        ToolMessage("sunny", tool_call_id=call_id, name="get_weather"),
    ]


def test_a_tool_conversation_is_sent_in_the_form_the_api_takes() -> None:
    shaped = quiet(messages=_tool_turn(), tools=[WEATHER])
    assert shaped["messages"] == [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'},
                }
            ],
            "reasoning_content": "Thinking.",
        },
        {"role": "tool", "content": "sunny", "tool_call_id": "call_1"},
    ]
    check(body(shaped))


def test_reasoning_is_sent_back_with_tool_calls_only() -> None:
    history = [
        HumanMessage("hi"),
        AIMessage("hello", additional_kwargs={"reasoning_content": "A greeting."}),
        *_tool_turn(),
    ]
    messages = quiet(messages=history, tools=[WEATHER])["messages"]
    assert messages[1] == {"role": "assistant", "content": "hello"}
    assert messages[3]["reasoning_content"] == "Thinking."


def test_reasoning_kept_as_a_content_block_is_sent_back_too() -> None:
    message = AIMessage(
        [{"type": "reasoning", "reasoning": "Thinking."}, {"type": "text", "text": "Checking."}],
        tool_calls=[{"name": "get_weather", "args": {}, "id": "call_1"}],
    )
    history = [HumanMessage("weather?"), message, ToolMessage("sunny", tool_call_id="call_1")]
    sent = quiet(messages=history, tools=[WEATHER])["messages"][1]
    assert sent["content"] == "Checking."
    assert sent["reasoning_content"] == "Thinking."


def test_tool_call_ids_the_api_would_refuse_are_rewritten_on_both_sides() -> None:
    history = [
        HumanMessage("weather?"),
        AIMessage("", tool_calls=[{"name": "get_weather", "args": {}, "id": "toolu:01/A b"}]),
        ToolMessage("sunny", tool_call_id="toolu:01/A b"),
    ]
    messages = quiet(messages=history, tools=[WEATHER])["messages"]
    assert messages[1]["tool_calls"][0]["id"] == "toolu_01_A_b"
    assert messages[2]["tool_call_id"] == "toolu_01_A_b"
    check(body(quiet(messages=history, tools=[WEATHER])))


def test_a_tool_call_id_used_twice_is_made_unique() -> None:
    history = [*_tool_turn(), AIMessage("It is sunny."), *_tool_turn()]
    messages = quiet(messages=history, tools=[WEATHER])["messages"]
    assert [messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"]] == ["call_1", "call_1"]
    assert [messages[5]["tool_calls"][0]["id"], messages[6]["tool_call_id"]] == [
        "call_1_2",
        "call_1_2",
    ]


def test_long_tool_call_ids_stay_within_the_limit_and_apart() -> None:
    long = "x" * 200
    history = [
        HumanMessage("go"),
        AIMessage(
            "",
            tool_calls=[
                {"name": "get_weather", "args": {}, "id": long},
                {"name": "get_weather", "args": {}, "id": long + "y"},
            ],
        ),
        ToolMessage("a", tool_call_id=long),
        ToolMessage("b", tool_call_id=long + "y"),
    ]
    messages = quiet(messages=history, tools=[WEATHER])["messages"]
    ids = [call["id"] for call in messages[1]["tool_calls"]]
    assert len(set(ids)) == 2
    assert all(len(i) <= 128 for i in ids)
    assert [messages[2]["tool_call_id"], messages[3]["tool_call_id"]] == ids


def test_half_written_tool_arguments_in_a_history_do_not_block_the_conversation() -> None:
    cut_off = AIMessage(
        "",
        invalid_tool_calls=[
            {"name": "get_weather", "args": '{"city": "Lis', "id": "call_1", "error": "cut off"}
        ],
    )
    history = [
        HumanMessage("weather?"),
        cut_off,
        ToolMessage("Error: invalid arguments", tool_call_id="call_1"),
    ]
    shaped = quiet(messages=history, tools=[WEATHER])
    assert shaped["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"
    check(body(shaped))


def test_a_structured_tool_result_is_sent_as_json() -> None:
    result = ToolMessage([{"type": "json", "value": {"temp": 21}}], tool_call_id="call_1")
    history = [*_tool_turn()[:2], result]
    content = quiet(messages=history, tools=[WEATHER])["messages"][2]["content"]
    assert json.loads(content) == [{"type": "json", "value": {"temp": 21}}]


def test_a_tool_result_made_of_text_parts_is_joined() -> None:
    result = ToolMessage(
        [{"type": "text", "text": "sunny, "}, {"type": "text", "text": "21C"}],
        tool_call_id="call_1",
    )
    history = [*_tool_turn()[:2], result]
    assert quiet(messages=history, tools=[WEATHER])["messages"][2]["content"] == "sunny, 21C"


def test_shape_messages_keeps_only_the_message_fields_the_api_takes() -> None:
    shaped = shape_messages(
        [
            {
                "role": "assistant",
                "content": "hi",
                "name": "bot",
                "audio": {"id": "a"},
                "refusal": None,
            }
        ],
        [AIMessage("hi")],
    )
    assert shaped == [{"role": "assistant", "content": "hi"}]


# Tools


def test_tools_are_sent_as_plain_function_definitions() -> None:
    tool = {**WEATHER, "cache_control": {"type": "ephemeral"}}
    shaped = quiet(tools=[tool], tool_choice="auto", parallel_tool_calls=False)
    assert shaped["tools"] == [WEATHER]
    assert shaped["tool_choice"] == "auto"
    assert shaped["parallel_tool_calls"] is False
    check(body(shaped))


def test_strict_tools_are_sent_without_strict_and_say_so() -> None:
    strict = {"type": "function", "function": {**WEATHER["function"], "strict": True}}
    with pytest.warns(OathbreakerWarning, match="`get_weather`"):
        shaped = shape(tools=[strict])
    assert shaped["tools"] == [WEATHER]
    check(body(shaped))


def test_strict_tools_beside_a_response_format_are_not_worth_a_warning() -> None:
    # LangChain's agents mark every tool strict when they ask for a response
    # format, because OpenAI requires it. Nobody chose it, so nobody is warned.
    strict = {"type": "function", "function": {**WEATHER["function"], "strict": True}}
    shaped = quiet(tools=[strict], response_format={"type": "json_object"})
    assert shaped["tools"] == [WEATHER]
    check(body(shaped))


def test_strict_false_is_kept() -> None:
    relaxed = {"type": "function", "function": {**WEATHER["function"], "strict": False}}
    shaped = quiet(tools=[relaxed])
    assert shaped["tools"][0]["function"]["strict"] is False
    check(body(shaped))


def test_tools_that_are_not_functions_are_refused() -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="web_search"):
        shape(tools=[{"type": "web_search"}])


def test_without_tools_there_is_no_tool_choice() -> None:
    assert set(quiet(tools=[], tool_choice="auto", parallel_tool_calls=True)) == {
        "model",
        "messages",
    }


def test_any_means_required() -> None:
    assert quiet(tools=[WEATHER], tool_choice="any")["tool_choice"] == "required"


# Response formats


class Joke(BaseModel):
    """A joke to tell the user."""

    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")
    rating: int | None = Field(default=None, description="How funny it is, from 1 to 10")


class JokeDict(TypedDict):
    """A joke to tell the user."""

    setup: str
    punchline: str


def test_a_pydantic_class_becomes_a_json_schema_format() -> None:
    made = response_format_for(Joke)
    assert made["type"] == "json_schema"
    spec = made["json_schema"]
    assert spec["name"] == "Joke"
    assert spec["description"] == "A joke to tell the user."
    assert spec["schema"]["required"] == ["setup", "punchline"]
    assert "strict" not in spec


def test_strict_is_sent_only_when_asked_for() -> None:
    assert response_format_for(Joke, strict=True)["json_schema"]["strict"] is True
    assert (
        response_format_for(Joke, strict=True)["json_schema"]["schema"]["additionalProperties"]
        is False
    )
    assert response_format_for(Joke, strict=False)["json_schema"]["strict"] is False


def test_other_schema_kinds_become_json_schema_formats() -> None:
    assert response_format_for(JokeDict)["json_schema"]["name"] == "JokeDict"
    plain = {"title": "Joke", "type": "object", "properties": {"setup": {"type": "string"}}}
    assert response_format_for(plain)["json_schema"] == {
        "name": "Joke",
        "schema": {"type": "object", "properties": {"setup": {"type": "string"}}},
    }


def test_ready_made_formats_keep_what_the_api_takes() -> None:
    assert response_format_for({"type": "json_object"}) == {"type": "json_object"}
    schema = {"type": "object", "properties": {}}
    ready = {
        "type": "json_schema",
        "json_schema": {"name": "joke", "schema": schema, "strict": True, "x": 1},
    }
    assert response_format_for(ready) == {
        "type": "json_schema",
        "json_schema": {"name": "joke", "schema": schema, "strict": True},
    }
    assert response_format_for({"name": "joke", "schema": schema})["json_schema"]["name"] == "joke"


def test_a_name_the_api_would_refuse_is_made_acceptable() -> None:
    schema = {"type": "object", "properties": {}}
    made = response_format_for({"name": "Response[Joke] v2", "schema": schema})
    assert made["json_schema"]["name"] == "Response_Joke__v2"
    assert (
        response_format_for({"name": "n" * 80, "schema": schema})["json_schema"]["name"] == "n" * 64
    )


def test_a_long_description_is_shortened_to_what_the_api_takes() -> None:
    schema = {"type": "object", "properties": {}}
    made = response_format_for({"name": "joke", "schema": schema, "description": "é" * 2000})
    assert len(made["json_schema"]["description"].encode()) == 1024


def test_the_response_format_travels_in_extra_body() -> None:
    shaped = quiet(response_format=Joke, stream=False)
    assert "response_format" not in shaped
    assert shaped["extra_body"]["response_format"]["json_schema"]["name"] == "Joke"
    check(body(shaped))
