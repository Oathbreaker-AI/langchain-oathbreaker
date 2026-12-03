"""Oathbreaker chat models for LangChain."""

from __future__ import annotations

import json
import math
import os
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import Any, Literal, Self, TypeAlias, cast

import openai
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import ContextOverflowError, LangChainException
from langchain_core.language_models import (
    LangSmithParams,
    LanguageModelInput,
    ModelProfile,
)
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableMap,
    RunnablePassthrough,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, secret_from_env
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.utils.pydantic import is_basemodel_subclass
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from langchain_oathbreaker._models import API_BASE, model_profile
from langchain_oathbreaker._requests import (
    OathbreakerWarning,
    UnsupportedByOathbreaker,
    _warn,
    response_format_for,
    shape_payload,
)
from langchain_oathbreaker._stop import StreamCutter, cut, stop_list
from langchain_oathbreaker._version import __version__

__all__ = [
    "ChatOathbreaker",
    "IncompleteToolCallError",
    "OathbreakerContextOverflowError",
    "OathbreakerWarning",
    "UnsupportedByOathbreaker",
]

_DictOrPydanticClass: TypeAlias = dict[str, Any] | type[BaseModel]
_DictOrPydantic: TypeAlias = dict[str, Any] | BaseModel

_STOPPED = {"finish_reason": "stop", "normalized_finish_reason": "stop"}


class OathbreakerContextOverflowError(openai.BadRequestError, ContextOverflowError):
    """The request was too long for the model.

    LangChain's summarization middleware catches `ContextOverflowError` and
    tries again with a shorter history.
    """


class IncompleteToolCallError(LangChainException):
    """The answer reached its output limit in the middle of a tool call.

    The API reference says never to run an incomplete tool call. LangChain
    fills in the missing end of a streamed call's arguments and would hand the
    call to an agent as if it were whole, so this class raises instead.
    """


_INCOMPLETE = (
    "The answer reached its output limit in the middle of a tool call, so the "
    "call is incomplete and was not passed on. Raise `max_tokens`, or lower "
    "`reasoning_effort`: reasoning counts towards the same limit."
)


def _is_whole(arguments: Any) -> bool:
    """Whether a tool call's arguments are a complete JSON object."""
    if not isinstance(arguments, str):
        return False
    try:
        return isinstance(json.loads(arguments), dict)
    except ValueError:
        return False


def _raise_if_cut_off(response: dict | openai.BaseModel) -> None:
    """Raise when a finished answer holds a tool call that the output limit cut short."""
    body = response if isinstance(response, dict) else response.model_dump()
    for choice in body.get("choices") or []:
        if choice.get("finish_reason") != "length":
            continue
        for call in (choice.get("message") or {}).get("tool_calls") or []:
            if not _is_whole((call.get("function") or {}).get("arguments")):
                raise IncompleteToolCallError(_INCOMPLETE)


class _ToolCallWatch:
    """Follows the tool calls of a streamed answer as their pieces arrive."""

    def __init__(self) -> None:
        self._arguments: dict[int, str] = {}
        self._finish: str | None = None

    def see(self, chunk: ChatGenerationChunk) -> None:
        message = chunk.message
        if isinstance(message, AIMessageChunk):
            for piece in message.tool_call_chunks:
                index = piece.get("index") or 0
                self._arguments[index] = self._arguments.get(index, "") + (piece.get("args") or "")
        finish = (chunk.generation_info or {}).get("finish_reason")
        if finish:
            self._finish = finish

    def check(self) -> None:
        """Raise when the stream ended at the output limit with a call unfinished."""
        if self._finish == "length" and not all(map(_is_whole, self._arguments.values())):
            raise IncompleteToolCallError(_INCOMPLETE)


def _raise_if_too_long(error: openai.APIStatusError) -> None:
    if error.code in ("context_limit", "body_too_large"):
        raise OathbreakerContextOverflowError(
            message=error.message, response=error.response, body=error.body
        ) from error


def _client_headers(api_key: str, custom: Mapping[str, str] | None) -> dict[str, Any]:
    """Headers for the HTTP client, with nothing from an OpenAI setup in them.

    The OpenAI SDK adds an organization, a project and any `OPENAI_CUSTOM_HEADERS`
    it finds in the environment to every request it sends, whatever the address.
    Those belong to an OpenAI account, so they are held back from Oathbreaker.
    """
    headers: dict[str, Any] = {
        "OpenAI-Organization": openai.Omit(),
        "OpenAI-Project": openai.Omit(),
    }
    authorized = False
    for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").split("\n"):
        name, colon, _ = line.partition(":")
        name = name.strip()
        if not colon or not name:
            continue
        if name.lower() == "authorization" and not authorized:
            # Left alone, this would replace the Oathbreaker key on every
            # request. The SDK lets a header passed here win over one from the
            # environment only when the two are spelled alike, so the
            # environment's spelling is used.
            headers[name] = f"Bearer {api_key}"
            authorized = True
        else:
            headers[name] = openai.Omit()
    # The JavaScript package has the same name; the note in brackets tells them apart.
    headers["User-Agent"] = f"langchain-oathbreaker/{__version__} (python)"
    headers.update(custom or {})
    return headers


def _cut_result(result: ChatResult, stops: tuple[str, ...]) -> ChatResult:
    """Cut a finished answer at the first stop sequence."""
    generations: list[ChatGeneration] = []
    for generation in result.generations:
        message = generation.message
        if isinstance(message, AIMessage) and isinstance(message.content, str):
            kept, found = cut(message.content, stops)
            if found:
                # Had the model stopped there, it would not have gone on to call tools.
                message = message.model_copy(
                    update={"content": kept, "tool_calls": [], "invalid_tool_calls": []}
                )
                generation = ChatGeneration(
                    message=message,
                    generation_info={**(generation.generation_info or {}), **_STOPPED},
                )
        generations.append(generation)
    return ChatResult(generations=generations, llm_output=result.llm_output)


def _cut_chunk(chunk: ChatGenerationChunk, cutter: StreamCutter) -> ChatGenerationChunk | None:
    """Apply the stop sequences to one streamed chunk.

    Returns `None` when the chunk has nothing left to pass on.
    """
    message = chunk.message
    info = chunk.generation_info
    content = message.content
    if not isinstance(message, AIMessageChunk) or not isinstance(content, str):
        return chunk
    ended = bool(info and info.get("finish_reason"))
    if cutter.found:
        # The answer is already cut. What still matters is how the request
        # ended and what it cost.
        if not ended and message.usage_metadata is None:
            return None
        message = message.model_copy(
            update={
                "content": "",
                "additional_kwargs": {},
                "tool_call_chunks": [],
                "tool_calls": [],
                "invalid_tool_calls": [],
            }
        )
    else:
        text = cutter.feed(content)
        if ended and not cutter.found:
            # Text held back in case it began a stop sequence did not.
            text += cutter.flush()
        if text != content:
            message = message.model_copy(update={"content": text})
    if cutter.found and ended:
        info = {**(info or {}), **_STOPPED}
    return ChatGenerationChunk(message=message, generation_info=info)


def _reasoning_text(message: Any) -> str | None:
    """Read the reasoning text from an answer or a streamed delta."""
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key) if isinstance(message, Mapping) else getattr(message, key, None)
        if isinstance(value, str) and value:
            return value
    return None


class ChatOathbreaker(BaseChatOpenAI):
    """Chat models served by [Oathbreaker AI](https://oathbreaker.ai).

    Oathbreaker is a prepaid API with an OpenAI-style Chat Completions endpoint.
    This class sends each request in the form that endpoint accepts and keeps
    the model's reasoning text, which `ChatOpenAI` pointed at the same endpoint
    does not do.

    Setup:
        Install `langchain-oathbreaker` and set `OATHBREAKER_API_KEY`. Create a
        key at https://oathbreaker.ai/dashboard.

        ```bash
        pip install -U langchain-oathbreaker
        export OATHBREAKER_API_KEY="your-api-key"
        ```

    Key init args — completion params:
        model:
            The model to use, such as `'oathbreaker-glm-5.3'`.
        temperature:
            Sampling temperature, from 0 to 2.
        max_tokens:
            The most tokens the model may write. Reasoning and the answer share
            this budget. The API uses 8,192 when it is not set.
        reasoning_effort:
            `'low'`, `'high'` or `'max'`.

    Key init args — client params:
        timeout:
            Seconds to wait for a request. Defaults to 650, because a generation
            can run for up to ten minutes.
        max_retries:
            How often to repeat a failed request. Defaults to 0: a timeout does
            not show that nothing was charged, so check usage before repeating.
        api_key:
            Oathbreaker API key. Read from `OATHBREAKER_API_KEY` if not passed.
        base_url:
            API address. Read from `OATHBREAKER_BASE_URL` if not passed, and
            otherwise `https://oathbreaker.ai/v1`.

    Instantiate:
        ```python
        from langchain_oathbreaker import ChatOathbreaker

        model = ChatOathbreaker(
            model="oathbreaker-glm-5.3",
            max_tokens=2048,
            reasoning_effort="low",
        )
        ```

    Invoke:
        ```python
        messages = [
            ("system", "You translate English to French."),
            ("human", "I love programming."),
        ]
        ai_msg = model.invoke(messages)
        ai_msg.content
        ```

    Stream:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

    Async:
        ```python
        await model.ainvoke(messages)
        ```

    Tool calling:
        ```python
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location.'''

            location: str = Field(description="The city, such as Lisbon")


        model_with_tools = model.bind_tools([GetWeather])
        ai_msg = model_with_tools.invoke("What is the weather in Lisbon?")
        ai_msg.tool_calls
        ```

        Tool definitions are sent without `strict`, because the API does not
        enforce tool schemas. Check tool arguments in your own code.

    Structured output:
        ```python
        class Joke(BaseModel):
            '''A joke to tell the user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline of the joke")


        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

    Reasoning:
        ```python
        ai_msg = model.invoke("How many prime numbers are below 30?")
        ai_msg.additional_kwargs["reasoning_content"]
        ```

        When a message that calls tools is sent back in a conversation, its
        reasoning text goes with it, as the API asks.

    Token usage:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

    Stop sequences:
        The API has no stop sequences. When `stop` is passed, this class cuts
        the answer at the first stop sequence after it arrives. The model still
        writes its whole answer, and the account pays for all of it.
    """

    model_name: str = Field(alias="model")
    """The model to use, such as `oathbreaker-glm-5.3`."""
    api_key: SecretStr | None = Field(
        default_factory=secret_from_env("OATHBREAKER_API_KEY", default=None),
    )
    """Oathbreaker API key. Read from `OATHBREAKER_API_KEY` if not passed."""
    api_base: str = Field(
        alias="base_url",
        default_factory=from_env("OATHBREAKER_BASE_URL", default=API_BASE),
    )
    """API address. Read from `OATHBREAKER_BASE_URL` if not passed."""
    request_timeout: float | tuple[float, float] | Any | None = Field(
        default=650.0, alias="timeout"
    )
    """Seconds to wait for a request. A generation can run for up to ten minutes."""
    max_retries: int | None = 0
    """How often to repeat a failed request.

    A timeout does not show that nothing was charged, so the default is not to
    repeat.
    """

    model_config = ConfigDict(populate_by_name=True)

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "chat-oathbreaker"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """A map of constructor argument names to secret ids."""
        return {"api_key": "OATHBREAKER_API_KEY"}

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> LangSmithParams:
        ls_params = super()._get_ls_params(stop=stop, **kwargs)
        ls_params["ls_provider"] = "oathbreaker"
        return ls_params

    @model_validator(mode="after")
    def _set_oathbreaker_version(self) -> Self:
        """Record this package's version in the tracing metadata."""
        self._add_version("langchain-oathbreaker", __version__)
        return self

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Check the settings and build the HTTP clients."""
        api_key = self.api_key.get_secret_value() if self.api_key else ""
        if not api_key:
            msg = (
                "No Oathbreaker API key. Set OATHBREAKER_API_KEY or pass `api_key`. "
                "Create a key at https://oathbreaker.ai/dashboard"
            )
            raise ValueError(msg)
        if self.use_responses_api:
            msg = (
                "ChatOathbreaker sends requests to the Chat Completions endpoint. "
                "Remove `use_responses_api`."
            )
            raise ValueError(msg)
        if self.openai_proxy and "openai_proxy" in self.model_fields_set:
            msg = (
                "`openai_proxy` is not used by ChatOathbreaker. Pass "
                "`http_client=openai.DefaultHttpxClient(proxy=...)` and "
                "`http_async_client=openai.DefaultAsyncHttpxClient(proxy=...)` instead."
            )
            raise ValueError(msg)
        # The base class fills these from the OPENAI_* environment variables.
        # Nothing from an OpenAI account may reach Oathbreaker.
        self.openai_api_key = self.api_key
        self.openai_api_base = self.api_base
        self.openai_organization = None
        self.openai_proxy = None
        if self.stream_usage is None:
            # The API ends every stream with the usage for the request.
            self.stream_usage = True

        client_params: dict[str, Any] = {
            "api_key": api_key,
            "base_url": self.api_base,
            "timeout": self.request_timeout,
            "max_retries": self.max_retries or 0,
            "default_headers": _client_headers(api_key, self.default_headers),
            "default_query": self.default_query,
        }
        if not (self.client or None):
            self.root_client = openai.OpenAI(**client_params, http_client=self.http_client)
            self.client = self.root_client.chat.completions
        if not (self.async_client or None):
            self.root_async_client = openai.AsyncOpenAI(
                **client_params, http_client=self.http_async_client
            )
            self.async_client = self.root_async_client.chat.completions
        return self

    def _resolve_model_profile(self) -> ModelProfile | None:
        return cast("ModelProfile | None", model_profile(self.model_name))

    def _use_responses_api(self, payload: dict) -> bool:
        """Always Chat Completions, whatever the settings would mean to OpenAI."""
        return False

    def _stops(self, stop: list[str] | None) -> tuple[str, ...]:
        stops = stop_list(stop if stop is not None else self.stop)
        if stops:
            _warn(
                "Oathbreaker's API has no stop sequences, so the answer is cut at "
                "yours after it arrives. The model still writes its whole answer "
                "and the account pays for all of it; `max_tokens` limits that."
            )
        return stops

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        return shape_payload(payload, messages)

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        _raise_if_cut_off(response)
        result = super()._create_chat_result(response, generation_info)
        if result.llm_output is not None:
            result.llm_output["model_provider"] = "oathbreaker"
        choices = (
            response.get("choices")
            if isinstance(response, dict)
            else getattr(response, "choices", None)
        ) or []
        for index, generation in enumerate(result.generations):
            message = generation.message
            message.response_metadata["model_provider"] = "oathbreaker"
            if index >= len(choices):
                continue
            choice = choices[index]
            raw = (
                choice.get("message")
                if isinstance(choice, Mapping)
                else getattr(choice, "message", None)
            )
            reasoning = _reasoning_text(raw) if raw is not None else None
            if reasoning:
                message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation_chunk is None or not isinstance(generation_chunk.message, AIMessageChunk):
            return generation_chunk
        choices = chunk.get("choices") or []
        if choices:
            message = generation_chunk.message
            message.response_metadata["model_provider"] = "oathbreaker"
            reasoning = _reasoning_text(choices[0].get("delta") or {})
            if reasoning:
                message.additional_kwargs["reasoning_content"] = reasoning
        return generation_chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        stops = self._stops(stop)
        try:
            result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except openai.APIStatusError as error:
            _raise_if_too_long(error)
            raise
        return _cut_result(result, stops) if stops else result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        stops = self._stops(stop)
        try:
            result = await super()._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
        except openai.APIStatusError as error:
            _raise_if_too_long(error)
            raise
        return _cut_result(result, stops) if stops else result

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        stops = self._stops(stop)
        # With stop sequences, the chunks are cut here, so the callbacks are
        # called here too, with the text that is passed on.
        chunks = super()._stream(
            messages, stop=stop, run_manager=None if stops else run_manager, **kwargs
        )
        watch = _ToolCallWatch()
        try:
            if not stops:
                for chunk in chunks:
                    watch.see(chunk)
                    yield chunk
                watch.check()
                return
            cutter = StreamCutter(stops)
            # The stream is read to its end even after the cut. Closing it early
            # would cancel a request that is still charged as usual.
            for chunk in chunks:
                kept = _cut_chunk(chunk, cutter)
                if kept is None:
                    continue
                watch.see(kept)
                if run_manager:
                    run_manager.on_llm_new_token(kept.text, chunk=kept)
                yield kept
            rest = "" if cutter.found else cutter.flush()
            if rest:
                last = ChatGenerationChunk(message=AIMessageChunk(content=rest))
                if run_manager:
                    run_manager.on_llm_new_token(rest, chunk=last)
                yield last
            watch.check()
        except openai.APIStatusError as error:
            _raise_if_too_long(error)
            raise

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        stops = self._stops(stop)
        chunks = super()._astream(
            messages, stop=stop, run_manager=None if stops else run_manager, **kwargs
        )
        watch = _ToolCallWatch()
        try:
            if not stops:
                async for chunk in chunks:
                    watch.see(chunk)
                    yield chunk
                watch.check()
                return
            cutter = StreamCutter(stops)
            async for chunk in chunks:
                kept = _cut_chunk(chunk, cutter)
                if kept is None:
                    continue
                watch.see(kept)
                if run_manager:
                    await run_manager.on_llm_new_token(kept.text, chunk=kept)
                yield kept
            rest = "" if cutter.found else cutter.flush()
            if rest:
                last = ChatGenerationChunk(message=AIMessageChunk(content=rest))
                if run_manager:
                    await run_manager.on_llm_new_token(rest, chunk=last)
                yield last
            watch.check()
        except openai.APIStatusError as error:
            _raise_if_too_long(error)
            raise

    def get_num_tokens_from_messages(
        self,
        messages: Sequence[BaseMessage],
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool] | None = None,
        **kwargs: Any,
    ) -> int:
        """Estimate how many tokens `messages` will use.

        This is an estimate of about four characters to a token, for trimming a
        history before it is sent. The API's own count for a finished request is
        in `usage_metadata`.

        Args:
            messages: The messages to count.
            tools: Tools to count with them, as `bind_tools` takes them.
            **kwargs: Ignored. Accepted so that calls written for `ChatOpenAI` work.

        Returns:
            The estimated number of tokens.
        """
        formatted: list[BaseTool | dict[str, Any]] | None = (
            [convert_to_openai_tool(tool) for tool in tools] if tools else None
        )
        return count_tokens_approximately(messages, tools=formatted)

    def get_num_tokens(self, text: str) -> int:
        """Estimate how many tokens `text` will use.

        The same estimate as `get_num_tokens_from_messages`, about four characters
        to a token. Nothing is downloaded or sent.

        Args:
            text: The text to count.

        Returns:
            The estimated number of tokens.
        """
        return math.ceil(len(text) / 4)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict | str | bool | None = None,
        strict: bool | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: _DictOrPydanticClass | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools to this chat model.

        Args:
            tools: The tools the model may call. Anything
                `langchain_core.utils.function_calling.convert_to_openai_tool`
                accepts.
            tool_choice: Which tool the model must call: a tool name, `'auto'`,
                `'none'`, or `'required'` (also `'any'` or `True`) for at least one.
            strict: Oathbreaker does not enforce tool schemas, so tools are sent
                without `strict` whatever is passed here. With `True`, and no
                `response_format`, a warning says so. Passed on to
                `response_format` when that is a schema.
            parallel_tool_calls: Set to `False` to ask for one tool call at a time.
            response_format: A schema for the answer the model gives when it calls
                no tool. The API passes it to the model and does not check the
                answer, so validate what comes back.
            **kwargs: Passed on to `bind`.

        Returns:
            A runnable that takes the same input as a chat model.
        """
        if strict and response_format is None:
            _warn(
                "Oathbreaker does not enforce strict tool schemas, so the tools are "
                "bound without `strict`. Check tool arguments in your own code."
            )
        bound = super().bind_tools(
            tools,
            tool_choice=tool_choice,
            strict=False if strict is False else None,
            parallel_tool_calls=parallel_tool_calls,
            **kwargs,
        )
        if response_format is None:
            return bound
        ready_made = isinstance(response_format, dict) and response_format.get("type") in (
            "json_schema",
            "json_object",
        )
        return bound.bind(
            response_format=response_format_for(
                response_format, strict=None if ready_made else strict
            )
        )

    def with_structured_output(
        self,
        schema: _DictOrPydanticClass | None = None,
        *,
        method: Literal["function_calling", "json_mode", "json_schema"] = "function_calling",
        include_raw: bool = False,
        strict: bool | None = None,
        tools: list | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, _DictOrPydantic]:
        """Return a model whose answers follow `schema`.

        Args:
            schema: A Pydantic class, a `TypedDict`, a JSON Schema or an OpenAI
                tool definition. With a Pydantic class the result is an instance
                of it, checked by Pydantic. Otherwise it is a `dict` and is not
                checked.
            method: How the model is asked for the structure:

                - `'function_calling'` (the default) binds the schema as a tool
                  and requires the model to call it.
                - `'json_schema'` sends the schema as `response_format`. The API
                  passes it to the model and does not check the answer.
                - `'json_mode'` asks for a JSON object. Describe the fields you
                  want in the prompt.
            include_raw: If `True`, return a `dict` with `'raw'` (the model's
                message), `'parsed'` and `'parsing_error'` instead of raising when
                the answer does not parse.
            strict: With `'json_schema'`, sent along with the schema. With
                `'function_calling'` it has no effect, because Oathbreaker does
                not enforce tool schemas.
            tools: Tools the model may call instead of answering, for
                `'json_schema'`. The result is `None` when it calls one.
            **kwargs: Passed on to `bind`.

        Returns:
            A runnable that takes the same input as a chat model and returns the
            parsed answer.
        """
        if method != "json_schema":
            return super().with_structured_output(
                schema, method=method, include_raw=include_raw, strict=strict, **kwargs
            )
        if schema is None:
            msg = "`schema` is required when `method` is 'json_schema'."
            raise ValueError(msg)
        # The base class has the OpenAI SDK parse this answer, and the SDK only
        # does that for strict tools, which Oathbreaker does not offer. The
        # answer is parsed here instead.
        bind_kwargs: dict[str, Any] = {
            "response_format": response_format_for(schema, strict=strict),
            "ls_structured_output_format": {
                "kwargs": {"method": method, "strict": strict},
                "schema": schema,
            },
            **kwargs,
        }
        if tools:
            bind_kwargs["tools"] = [convert_to_openai_tool(tool) for tool in tools]
        llm = self.bind(**bind_kwargs)
        parser: Runnable = (
            PydanticOutputParser(pydantic_object=schema)
            if isinstance(schema, type) and is_basemodel_subclass(schema)
            else JsonOutputParser()
        )
        if tools:
            parse = parser
            parser = RunnableLambda(
                lambda message: (
                    None if getattr(message, "tool_calls", None) else parse.invoke(message)
                )
            )
        if not include_raw:
            return llm | parser
        parser_assign = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
        )
        parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
        return RunnableMap(raw=llm) | parser_assign.with_fallbacks(
            [parser_none], exception_key="parsing_error"
        )
