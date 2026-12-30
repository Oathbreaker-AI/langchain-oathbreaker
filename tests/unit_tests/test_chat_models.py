"""`ChatOathbreaker` against a local stand-in for the API.

The stand-in refuses what the API reference says the API refuses, so these
tests fail if a request carries anything the API does not take.
"""

from __future__ import annotations

import warnings
from typing import Any

import openai
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain_oathbreaker import (
    ChatOathbreaker,
    IncompleteToolCallError,
    OathbreakerContextOverflowError,
    OathbreakerWarning,
    UnsupportedByOathbreaker,
    __version__,
)
from langchain_oathbreaker._models import _MODELS
from tests.unit_tests.mock_api import MODELS, NO_CREDIT_KEY, RATE_LIMITED_KEY, REASONING, MockApi

MODEL = "oathbreaker-glm-5.3"


@tool
def get_weather(city: str) -> str:
    """Get the weather in a city."""
    return f"Sunny in {city}."


class Joke(BaseModel):
    """A joke to tell the user."""

    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")


class JokeDict(TypedDict):
    """A joke to tell the user."""

    setup: str
    punchline: str


def chat(api: MockApi, **settings: Any) -> ChatOathbreaker:
    return ChatOathbreaker(
        **{"model": MODEL, "api_key": api.key, "base_url": api.base_url, **settings}
    )


def test_the_stand_in_serves_the_models_this_package_knows() -> None:
    assert {
        name: (m.name, m.context_length, m.max_output_tokens) for name, m in _MODELS.items()
    } == MODELS


# Setting up


def test_the_key_and_address_come_from_oathbreaker_variables(
    api: MockApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OATHBREAKER_API_KEY", api.key)
    monkeypatch.setenv("OATHBREAKER_BASE_URL", api.base_url)
    assert ChatOathbreaker(model=MODEL).invoke("Reply with exactly: ready").content == "ready"


def test_defaults() -> None:
    model = ChatOathbreaker(model=MODEL, api_key="k")
    assert model.api_base == "https://oathbreaker.ai/v1"
    assert model.request_timeout == 650
    assert model.max_retries == 0
    assert model.root_client.max_retries == 0
    assert str(model.root_client.base_url) == "https://oathbreaker.ai/v1/"
    assert model._llm_type == "chat-oathbreaker"
    assert model._get_ls_params()["ls_provider"] == "oathbreaker"


def test_a_missing_key_is_an_error_even_with_an_openai_key_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    with pytest.raises(ValueError, match="OATHBREAKER_API_KEY"):
        ChatOathbreaker(model=MODEL)


@pytest.mark.parametrize("authorization", ["Authorization", "authorization", "AUTHORIZATION"])
def test_nothing_from_an_openai_setup_reaches_oathbreaker(
    api: MockApi, monkeypatch: pytest.MonkeyPatch, authorization: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-key")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "sk-admin-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-secret")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-secret")
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        f"{authorization}: Bearer sk-ambient\nX-Corp-Token: corp-secret",
    )
    model = chat(api)
    assert model.invoke("Reply with exactly: ok").content == "ok"
    list(model.stream("Reply with exactly: ok"))
    for request in api.requests:
        assert request.headers["authorization"] == f"Bearer {api.key}"
        sent = " ".join(f"{name}={value}" for name, value in request.headers.items())
        for secret in (
            "sk-openai-key",
            "sk-admin-key",
            "sk-ambient",
            "org-secret",
            "proj-secret",
            "corp-secret",
        ):
            assert secret not in sent
        assert "openai-organization" not in request.headers
        assert "openai-project" not in request.headers
        assert "x-corp-token" not in request.headers
    assert model.openai_api_key.get_secret_value() == api.key
    assert model.openai_api_base == api.base_url
    assert model.openai_organization is None


def test_requests_name_this_package(api: MockApi) -> None:
    chat(api).invoke("hi")
    assert api.last.headers["user-agent"] == f"langchain-oathbreaker/{__version__} (python)"
    assert api.last.path == "/v1/chat/completions"


def test_your_own_headers_are_sent(api: MockApi) -> None:
    chat(api, default_headers={"User-Agent": "my-app/1.0", "X-Mine": "yes"}).invoke("hi")
    assert api.last.headers["user-agent"] == "my-app/1.0"
    assert api.last.headers["x-mine"] == "yes"


def test_settings_that_belong_to_the_responses_api_are_refused_or_translated(api: MockApi) -> None:
    with pytest.raises(ValueError, match="Chat Completions"):
        chat(api, use_responses_api=True)
    with pytest.raises(ValueError, match="http_client"):
        chat(api, openai_proxy="http://127.0.0.1:9")
    model = chat(api, reasoning={"effort": "max"}, output_version="responses/v1")
    assert model.invoke("Reply with exactly: ok").text == "ok"
    assert api.last.path == "/v1/chat/completions"
    assert api.last.body["reasoning_effort"] == "max"


def test_the_profile_tells_langchain_the_limits() -> None:
    profile = ChatOathbreaker(model="oathbreaker-kimi-k3.1-pro", api_key="k").profile
    assert profile is not None
    assert profile["max_input_tokens"] == 524_288
    assert profile["max_output_tokens"] == 24_576
    assert profile["tool_calling"] is True
    assert profile["image_inputs"] is False
    assert ChatOathbreaker(model="a-model-added-later", api_key="k").profile in (None, {})
    qwen4 = ChatOathbreaker(model="oathbreaker-qwen4-35b-a3b", api_key="k").profile
    assert qwen4 is not None
    assert qwen4["max_input_tokens"] == 524_288
    assert qwen4["max_output_tokens"] == 24_576
    hy41 = ChatOathbreaker(model="oathbreaker-hy4.1-flash", api_key="k").profile
    assert hy41 is not None
    assert hy41["max_input_tokens"] == 356_882
    assert hy41["max_output_tokens"] == 32_768
    glimmer = ChatOathbreaker(model="oathbreaker-muse-glimmer-1.5", api_key="k").profile
    assert glimmer is not None
    assert glimmer["max_input_tokens"] == 131_072
    assert glimmer["max_output_tokens"] == 20_480
    glm54 = ChatOathbreaker(model="oathbreaker-glm-5.4", api_key="k").profile
    assert glm54 is not None
    assert glm54["max_input_tokens"] == 1_048_576
    assert glm54["max_output_tokens"] == 32_768
    for deepseek in ("oathbreaker-deepseek-v4.1-flash", "oathbreaker-deepseek-v4.1-flash-1214"):
        profile = ChatOathbreaker(model=deepseek, api_key="k").profile
        assert profile is not None
        assert profile["max_input_tokens"] == 1_048_576
        assert profile["max_output_tokens"] == 32_768
    # The API sets each model's default effort, so the package claims none.
    for model_id in (
        "oathbreaker-glm-5.3",
        "oathbreaker-kimi-k3.1-pro",
        "oathbreaker-qwen4-35b-a3b",
    ):
        profile = ChatOathbreaker(model=model_id, api_key="k").profile
        assert profile is not None
        assert "reasoning_effort_default" not in profile


# One answer


def test_invoke(api: MockApi) -> None:
    message = chat(api).invoke("Reply with exactly: Oathbreaker connected.")
    assert api.last.body == {
        "model": MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": "Reply with exactly: Oathbreaker connected."}],
    }
    assert message.content == "Oathbreaker connected."
    assert message.additional_kwargs["reasoning_content"] == REASONING
    assert message.content_blocks == [
        {"type": "reasoning", "reasoning": REASONING},
        {"type": "text", "text": "Oathbreaker connected."},
    ]
    assert message.response_metadata["model_provider"] == "oathbreaker"
    assert message.response_metadata["model_name"] == MODEL
    assert message.response_metadata["finish_reason"] == "stop"
    usage = message.usage_metadata
    assert usage is not None
    assert usage["input_tokens"] + usage["output_tokens"] == usage["total_tokens"]
    assert usage["output_token_details"]["reasoning"] > 0
    assert usage["input_token_details"]["cache_read"] == 0


def test_settings_are_sent_under_the_names_the_api_takes(api: MockApi) -> None:
    model = chat(api, max_tokens=2048, temperature=0.3, top_p=0.8, reasoning_effort="high")
    model.invoke([SystemMessage("Be brief."), HumanMessage("hi")])
    assert api.last.body == {
        "model": MODEL,
        "stream": False,
        "max_tokens": 2048,
        "temperature": 0.3,
        "top_p": 0.8,
        "reasoning_effort": "high",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
    }


def test_settings_for_one_call(api: MockApi) -> None:
    chat(api, max_tokens=100).invoke(
        "hi", max_tokens=50, reasoning_effort="max", model="oathbreaker-glm-5.3-flash"
    )
    assert api.last.body["max_tokens"] == 50
    assert api.last.body["reasoning_effort"] == "max"
    assert api.last.body["model"] == "oathbreaker-glm-5.3-flash"


async def test_ainvoke(api: MockApi) -> None:
    message = await chat(api).ainvoke("Reply with exactly: async works")
    assert message.content == "async works"
    assert message.additional_kwargs["reasoning_content"] == REASONING


def test_batch(api: MockApi) -> None:
    answers = chat(api).batch(["Reply with exactly: a", "Reply with exactly: b"])
    assert [answer.content for answer in answers] == ["a", "b"]


def test_an_answer_cut_off_by_the_output_budget_says_so(api: MockApi) -> None:
    message = chat(api).invoke("[[length]]")
    assert message.content == ""
    assert message.response_metadata["finish_reason"] == "length"


def test_names_on_messages_do_not_break_the_request(api: MockApi) -> None:
    assert (
        chat(api).invoke([HumanMessage("Reply with exactly: hi Ada", name="ada")]).content
        == "hi Ada"
    )
    assert api.last.body["messages"] == [{"role": "user", "content": "Reply with exactly: hi Ada"}]


def test_images_are_refused_before_anything_is_sent(api: MockApi) -> None:
    picture = HumanMessage(
        [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        ]
    )
    with pytest.raises(UnsupportedByOathbreaker, match="text only"):
        chat(api).invoke([picture])
    assert api.requests == []


def test_token_estimates_work_for_trimming(api: MockApi) -> None:
    model = chat(api)
    short = model.get_num_tokens_from_messages([HumanMessage("hi")])
    long = model.get_num_tokens_from_messages([HumanMessage("hi " * 400)], tools=[get_weather])
    assert 0 < short < long
    assert model.get_num_tokens("hello there") > 0
    assert api.requests == []


# Streaming


def test_stream(api: MockApi) -> None:
    chunks = list(chat(api).stream("Reply with exactly: one two three four"))
    assert len(chunks) > 3
    whole = chunks[0]
    for chunk in chunks[1:]:
        whole += chunk
    assert isinstance(whole, AIMessageChunk)
    assert whole.content == "one two three four"
    assert whole.additional_kwargs["reasoning_content"] == REASONING
    assert whole.response_metadata["model_provider"] == "oathbreaker"
    assert whole.response_metadata["finish_reason"] == "stop"
    assert whole.usage_metadata is not None
    assert whole.usage_metadata["total_tokens"] > 0
    assert api.last.body["stream"] is True
    assert api.last.body["stream_options"] == {"include_usage": True}


async def test_astream(api: MockApi) -> None:
    whole = None
    async for chunk in chat(api).astream("Reply with exactly: one two three four"):
        whole = chunk if whole is None else whole + chunk
    assert whole is not None
    assert whole.content == "one two three four"
    assert whole.additional_kwargs["reasoning_content"] == REASONING
    assert whole.usage_metadata is not None


def test_streaming_set_on_the_model(api: MockApi) -> None:
    assert chat(api, streaming=True).invoke("Reply with exactly: streamed").content == "streamed"
    assert api.last.body["stream"] is True


# Tools


def test_a_tool_conversation(api: MockApi) -> None:
    model = chat(api).bind_tools([get_weather])
    question = HumanMessage("[[tool]] What is the weather in Lisbon?")
    asked = model.invoke([question])
    assert asked.content == ""
    assert asked.response_metadata["finish_reason"] == "tool_calls"
    assert [call["name"] for call in asked.tool_calls] == ["get_weather"]
    assert asked.tool_calls[0]["args"] == {"city": "test"}
    assert api.last.body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather in a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    result = get_weather.invoke(asked.tool_calls[0])
    assert isinstance(result, ToolMessage)
    answer = model.invoke([question, asked, result])
    assert answer.content == "Tool result received: Sunny in test."
    sent = api.last.body["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": asked.tool_calls[0]["id"],
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "test"}'},
            }
        ],
        "reasoning_content": REASONING,
    }
    assert sent[2] == {
        "role": "tool",
        "content": "Sunny in test.",
        "tool_call_id": asked.tool_calls[0]["id"],
    }


def test_a_streamed_tool_call_is_put_together(api: MockApi) -> None:
    model = chat(api).bind_tools([get_weather])
    whole = None
    for chunk in model.stream("[[two]] weather in two places"):
        whole = chunk if whole is None else whole + chunk
    assert whole is not None
    assert [call["name"] for call in whole.tool_calls] == ["get_weather", "get_weather"]
    assert all(call["args"] == {"city": "test"} for call in whole.tool_calls)
    assert len({call["id"] for call in whole.tool_calls}) == 2
    assert whole.additional_kwargs["reasoning_content"] == REASONING
    assert whole.response_metadata["finish_reason"] == "tool_calls"


def test_a_tool_call_cut_off_at_the_output_limit_is_an_error(api: MockApi) -> None:
    # The API reference says never to run an incomplete tool call. Left alone,
    # LangChain fills in the end of a streamed call's arguments and hands the
    # call on as if it were whole.
    model = chat(api).bind_tools([get_weather])
    with pytest.raises(IncompleteToolCallError, match="max_tokens"):
        model.invoke("[[cut]] weather?")
    with pytest.raises(IncompleteToolCallError, match="max_tokens"):
        list(model.stream("[[cut]] weather?"))
    with pytest.raises(IncompleteToolCallError):
        chat(api, streaming=True).bind_tools([get_weather]).invoke("[[cut]] weather?")


async def test_a_tool_call_cut_off_at_the_output_limit_is_an_error_async(api: MockApi) -> None:
    model = chat(api).bind_tools([get_weather])
    with pytest.raises(IncompleteToolCallError):
        await model.ainvoke("[[cut]] weather?")
    with pytest.raises(IncompleteToolCallError):
        [chunk async for chunk in model.astream("[[cut]] weather?")]


def test_whole_tool_calls_at_the_output_limit_are_passed_on() -> None:
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    from langchain_oathbreaker.chat_models import _raise_if_cut_off, _ToolCallWatch

    def call(arguments: str) -> dict[str, Any]:
        function = {"name": "f", "arguments": arguments}
        return {"id": "call_1", "type": "function", "function": function}

    def answer(finish: str, arguments: str) -> dict[str, Any]:
        message = {"role": "assistant", "content": None, "tool_calls": [call(arguments)]}
        return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}

    _raise_if_cut_off(answer("length", '{"city": "Paris"}'))
    _raise_if_cut_off(answer("tool_calls", '{"city": "Par'))
    for cut in ('{"city": "Par', "", '"Paris"'):
        with pytest.raises(IncompleteToolCallError):
            _raise_if_cut_off(answer("length", cut))

    def piece(arguments: str, finish: str | None = None) -> ChatGenerationChunk:
        chunk = {"name": None, "args": arguments, "id": None, "index": 0, "type": "tool_call_chunk"}
        return ChatGenerationChunk(
            message=AIMessageChunk(content="", tool_call_chunks=[chunk]),
            generation_info={"finish_reason": finish} if finish else None,
        )

    watch = _ToolCallWatch()
    for chunk in (piece('{"city": '), piece('"Paris"}', "length")):
        watch.see(chunk)
    watch.check()

    watch = _ToolCallWatch()
    for chunk in (piece('{"city": '), piece('"Par', "length")):
        watch.see(chunk)
    with pytest.raises(IncompleteToolCallError):
        watch.check()


def test_a_stream_that_fails_after_it_started_is_an_error(api: MockApi) -> None:
    seen: list[str] = []
    stream = chat(api).stream("[[interrupted]]")

    def read() -> None:
        seen.extend(str(chunk.content) for chunk in stream)

    with pytest.raises(openai.APIError, match="The response was interrupted"):
        read()
    assert "".join(seen) == "This "
    assert len(api.requests) == 1


def test_a_history_written_by_another_provider_is_accepted(api: MockApi) -> None:
    # Other providers use tool call ids the API refuses, and repeat them.
    odd = "toolu:01/A b"
    history = [
        HumanMessage("Weather in Lisbon?"),
        AIMessage("", tool_calls=[{"name": "get_weather", "args": {"city": "Lisbon"}, "id": odd}]),
        ToolMessage("Sunny in Lisbon.", tool_call_id=odd),
        AIMessage("It is sunny in Lisbon."),
        HumanMessage("And in Porto?"),
        AIMessage("", tool_calls=[{"name": "get_weather", "args": {"city": "Porto"}, "id": odd}]),
        ToolMessage("Rain in Porto.", tool_call_id=odd),
    ]
    answer = chat(api).bind_tools([get_weather]).invoke(history)
    assert answer.content == "Tool result received: Rain in Porto."


def test_tool_choice(api: MockApi) -> None:
    chat(api).bind_tools([get_weather], tool_choice="any").invoke("hi")
    assert api.last.body["tool_choice"] == "required"
    chat(api).bind_tools(
        [get_weather], tool_choice="get_weather", parallel_tool_calls=False
    ).invoke("hi")
    assert api.last.body["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    assert api.last.body["parallel_tool_calls"] is False


def test_strict_tools_are_bound_without_strict_and_say_so(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning, match="strict"):
        model = chat(api).bind_tools([get_weather], strict=True)
    assert model.invoke("[[tool]] weather?").tool_calls
    assert "strict" not in api.last.body["tools"][0]["function"]
    assert "additionalProperties" not in api.last.body["tools"][0]["function"]["parameters"]


def test_a_response_format_beside_tools(api: MockApi) -> None:
    # This is how LangChain's agents ask for a provider's own structured output.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = chat(api).bind_tools([get_weather], strict=True, response_format=Joke)
        message = model.invoke("Tell me a joke")
    assert Joke.model_validate_json(message.text) == Joke(setup="test", punchline="test")
    assert "strict" not in api.last.body["tools"][0]["function"]
    spec = api.last.body["response_format"]["json_schema"]
    assert spec["name"] == "Joke"
    assert spec["strict"] is True


# Structured output


@pytest.mark.parametrize("method", ["function_calling", "json_schema"])
@pytest.mark.parametrize("schema", [Joke, JokeDict, Joke.model_json_schema()])
def test_structured_output(api: MockApi, method: str, schema: Any) -> None:
    result = chat(api).with_structured_output(schema, method=method).invoke("Tell me a joke")
    expected = {"setup": "test", "punchline": "test"}
    assert result == (Joke(**expected) if schema is Joke else expected)
    sent = api.last.body
    if method == "function_calling":
        assert sent["tool_choice"] == {
            "type": "function",
            "function": {"name": sent["tools"][0]["function"]["name"]},
        }
        assert sent["parallel_tool_calls"] is False
        assert "response_format" not in sent
    else:
        assert sent["response_format"]["type"] == "json_schema"
        assert "strict" not in sent["response_format"]["json_schema"]
        assert "tools" not in sent


def test_structured_output_is_function_calling_unless_told_otherwise(api: MockApi) -> None:
    assert chat(api).with_structured_output(Joke).invoke("Tell me a joke") == Joke(
        setup="test", punchline="test"
    )
    assert "tools" in api.last.body


def test_structured_output_json_mode(api: MockApi) -> None:
    result = chat(api).with_structured_output(method="json_mode").invoke("Answer in JSON")
    assert result == {"answer": "ok"}
    assert api.last.body["response_format"] == {"type": "json_object"}


def test_structured_output_strict(api: MockApi) -> None:
    chat(api).with_structured_output(Joke, method="json_schema", strict=True).invoke(
        "Tell me a joke"
    )
    spec = api.last.body["response_format"]["json_schema"]
    assert spec["strict"] is True
    assert spec["schema"]["additionalProperties"] is False
    with pytest.warns(OathbreakerWarning, match="strict"):
        model = chat(api).with_structured_output(Joke, strict=True)
    assert model.invoke("Tell me a joke") == Joke(setup="test", punchline="test")
    assert "strict" not in api.last.body["tools"][0]["function"]


def test_structured_output_with_the_raw_message(api: MockApi) -> None:
    result = (
        chat(api)
        .with_structured_output(Joke, method="json_schema", include_raw=True)
        .invoke("joke")
    )
    assert result["parsed"] == Joke(setup="test", punchline="test")
    assert result["parsing_error"] is None
    assert isinstance(result["raw"], AIMessage)

    class Strict(BaseModel):
        count: int

    failed = (
        chat(api)
        .with_structured_output(Strict, method="json_mode", include_raw=True)
        .invoke("Answer in JSON")
    )
    assert failed["parsed"] is None
    assert failed["parsing_error"] is not None


def test_structured_output_streams(api: MockApi) -> None:
    partial = list(chat(api).with_structured_output(JokeDict, method="json_schema").stream("joke"))
    assert partial[-1] == {"setup": "test", "punchline": "test"}


async def test_structured_output_async(api: MockApi) -> None:
    result = await chat(api).with_structured_output(Joke, method="json_schema").ainvoke("joke")
    assert result == Joke(setup="test", punchline="test")


def test_structured_output_beside_tools_gives_none_when_a_tool_is_called(api: MockApi) -> None:
    model = chat(api).with_structured_output(Joke, method="json_schema", tools=[get_weather])
    assert model.invoke("Tell me a joke") == Joke(setup="test", punchline="test")
    assert model.invoke("[[tool]] weather first") is None


# Stop sequences


class Tokens(BaseCallbackHandler):
    def __init__(self) -> None:
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.text += token


STOPPED = "Reply with exactly: Thought: look it up\nObservation: made up\nFinal"


def test_stop_sequences_cut_the_answer(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning, match="stop sequences"):
        message = chat(api).invoke(STOPPED, stop=["\nObservation:"])
    assert message.content == "Thought: look it up"
    assert message.response_metadata["finish_reason"] == "stop"
    assert message.usage_metadata is not None
    assert "stop" not in api.last.body


def test_stop_sequences_set_on_the_model(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning):
        message = chat(api, stop=["\nObservation:"]).invoke(STOPPED)
    assert message.content == "Thought: look it up"
    assert "stop" not in api.last.body


def test_stop_sequences_cut_a_stream_and_still_report_usage(api: MockApi) -> None:
    seen = Tokens()
    with pytest.warns(OathbreakerWarning):
        chunks = list(
            chat(api).stream(STOPPED, stop=["\nObservation:"], config={"callbacks": [seen]})
        )
    whole = chunks[0]
    for chunk in chunks[1:]:
        whole += chunk
    assert whole.content == "Thought: look it up"
    assert seen.text == "Thought: look it up"
    assert whole.response_metadata["finish_reason"] == "stop"
    assert whole.usage_metadata is not None
    assert whole.usage_metadata["total_tokens"] > 0
    assert "stop" not in api.last.body


async def test_stop_sequences_cut_an_async_stream(api: MockApi) -> None:
    seen = Tokens()
    stream = chat(api).astream(STOPPED, stop=["\nObservation:"], config={"callbacks": [seen]})
    with pytest.warns(OathbreakerWarning):
        chunks = [chunk async for chunk in stream]
    whole = chunks[0]
    for chunk in chunks[1:]:
        whole += chunk
    assert whole.content == "Thought: look it up"
    assert seen.text == "Thought: look it up"
    assert whole.usage_metadata is not None


async def test_stop_sequences_cut_an_async_answer(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning):
        message = await chat(api).ainvoke(STOPPED, stop=["\nObservation:"])
    assert message.content == "Thought: look it up"


def test_a_stream_without_its_stop_sequence_arrives_whole(api: MockApi) -> None:
    with pytest.warns(OathbreakerWarning):
        chunks = list(
            chat(api).stream("Reply with exactly: a\nObstacle ahead\nOb", stop=["\nObservation:"])
        )
    assert "".join(chunk.text for chunk in chunks) == "a\nObstacle ahead\nOb"


def test_a_stop_sequence_ends_the_turn_before_a_tool_call(api: MockApi) -> None:
    # The stand-in never answers with both text and a tool call, so the answer
    # is built here the way the API would send it.
    model = chat(api)
    answer = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Let me check.\nObservation: sunny",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
    }
    from langchain_oathbreaker.chat_models import _cut_result

    cut = _cut_result(model._create_chat_result(answer), ("\nObservation:",)).generations[0]
    assert cut.message.content == "Let me check."
    assert cut.message.tool_calls == []
    assert cut.generation_info is not None
    assert cut.generation_info["finish_reason"] == "stop"


# Settings the API does not take


def test_settings_the_api_does_not_take_are_left_out_with_a_warning(api: MockApi) -> None:
    model = chat(api, seed=7, frequency_penalty=0.5, presence_penalty=0.1)
    with pytest.warns(OathbreakerWarning, match="`frequency_penalty`, `presence_penalty`, `seed`"):
        assert model.invoke("Reply with exactly: ok").content == "ok"
    assert set(api.last.body) == {"model", "messages", "stream"}


def test_settings_that_would_change_the_shape_of_the_answer_are_refused(api: MockApi) -> None:
    with pytest.raises(UnsupportedByOathbreaker, match="one answer"):
        chat(api, n=2).invoke("hi")
    with pytest.raises(UnsupportedByOathbreaker, match="log probabilities"):
        chat(api, logprobs=True).invoke("hi")
    assert api.requests == []


# Errors


def test_a_wrong_key(api: MockApi) -> None:
    with pytest.raises(openai.AuthenticationError, match="Provide a valid Oathbreaker API key"):
        chat(api, api_key="not-the-key").invoke("hi")


def test_no_credit(api: MockApi) -> None:
    with pytest.raises(openai.APIStatusError) as caught:
        chat(api, api_key=NO_CREDIT_KEY).invoke("hi")
    assert caught.value.status_code == 402
    assert caught.value.code == "insufficient_credit"


def test_a_failed_request_is_sent_once(api: MockApi) -> None:
    with pytest.raises(openai.RateLimitError):
        chat(api, api_key=RATE_LIMITED_KEY).invoke("hi")
    with pytest.raises(openai.InternalServerError):
        chat(api).invoke("[[down]]")
    assert len(api.requests) == 2


def test_a_request_that_is_too_long_is_a_context_overflow(api: MockApi) -> None:
    with pytest.raises(OathbreakerContextOverflowError, match="maximum context length") as caught:
        chat(api).invoke("[[context]]")
    assert isinstance(caught.value, ContextOverflowError)
    assert isinstance(caught.value, openai.BadRequestError)
    assert caught.value.code == "context_limit"
    with pytest.raises(ContextOverflowError):
        list(chat(api).stream("[[context]]"))
    with pytest.raises(ContextOverflowError) as too_large:
        chat(api).invoke("[[large]]")
    assert too_large.value.status_code == 413


async def test_a_request_that_is_too_long_is_a_context_overflow_async(api: MockApi) -> None:
    with pytest.raises(ContextOverflowError):
        await chat(api).ainvoke("[[context]]")
    with pytest.raises(ContextOverflowError):
        async for _ in chat(api).astream("[[context]]"):
            pass


# Agents


def test_a_langchain_agent_runs_a_tool_and_answers(api: MockApi) -> None:
    agents = pytest.importorskip("langchain.agents")
    agent = agents.create_agent(chat(api), tools=[get_weather], system_prompt="Be brief.")
    state = agent.invoke({"messages": [{"role": "user", "content": "[[tool]] Weather in Lisbon?"}]})
    assert [message.type for message in state["messages"]] == ["human", "ai", "tool", "ai"]
    assert state["messages"][-1].content == "Tool result received: Sunny in test."
    first, second = api.completions
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert second["messages"][2]["reasoning_content"] == REASONING
    assert set(second["messages"][3]) == {"role", "content", "tool_call_id"}


def test_a_langchain_agent_returns_structured_output(api: MockApi) -> None:
    agents = pytest.importorskip("langchain.agents")
    structured = pytest.importorskip("langchain.agents.structured_output")

    # LangChain picks the way to ask: with this model, a tool the model must call.
    agent = agents.create_agent(chat(api), tools=[], response_format=Joke)
    state = agent.invoke({"messages": [{"role": "user", "content": "Tell me a joke"}]})
    assert state["structured_response"] == Joke(setup="test", punchline="test")
    assert api.completions[-1]["tool_choice"] == "required"
    assert "response_format" not in api.completions[0]

    # Asked for explicitly, the schema goes to the model as a response format.
    # LangChain marks the tools strict for that, and they are sent without it.
    with warnings.catch_warnings():
        warnings.simplefilter("error", OathbreakerWarning)
        agent = agents.create_agent(
            chat(api), tools=[get_weather], response_format=structured.ProviderStrategy(Joke)
        )
        state = agent.invoke({"messages": [{"role": "user", "content": "Tell me a joke"}]})
    assert state["structured_response"] == Joke(setup="test", punchline="test")
    sent = api.completions[-1]
    assert sent["response_format"]["json_schema"]["name"] == "Joke"
    assert "strict" not in sent["tools"][0]["function"]
