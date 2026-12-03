"""Shape a Chat Completions request into the form Oathbreaker's API accepts.

The API takes a fixed set of request fields and refuses a request that carries
any other one (HTTP 400 `invalid_request`), before any credit is reserved. The
list is published at https://oathbreaker.ai/docs#requests. LangChain, and the
code built on it, adds fields that OpenAI accepts and Oathbreaker does not
list, such as a `name` on a message, `stop`, `seed` or `n`, so every request
goes through `shape_payload` before it is sent.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.utils.function_calling import convert_to_openai_function

# Every top-level field POST /v1/chat/completions accepts.
ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stream",
        "stream_options",
        "reasoning_effort",
        "response_format",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
    }
)

# Options for the HTTP call itself. They are not part of the request body.
_CLIENT_OPTIONS: frozenset[str] = frozenset({"extra_headers", "extra_query", "timeout"})

# Bookkeeping fields. Leaving them out cannot change an answer, so they are
# left out without a warning.
_BOOKKEEPING: frozenset[str] = frozenset(
    {
        "user",
        "metadata",
        "store",
        "service_tier",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "safety_identifier",
    }
)

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_CALL_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_ROLES = ("system", "user", "assistant", "tool")
_REASONING_BLOCKS = ("reasoning", "thinking", "redacted_thinking")
_DESCRIPTION_BYTES = 1024


class UnsupportedByOathbreaker(ValueError):
    """The request asks for something Oathbreaker's API does not offer."""


class OathbreakerWarning(UserWarning):
    """The request was changed so that Oathbreaker's API accepts it.

    Python shows each of these once. To silence them, or to turn them into
    errors while testing, filter on this class with the `warnings` module.
    """


def _warn(message: str) -> None:
    warnings.warn(message, OathbreakerWarning, stacklevel=3)


def _text(content: Any, *, role: str) -> str | None:
    """Join a message's text parts into one string. The models read text only."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, Sequence):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif isinstance(block, Mapping) and block.get("type") in _REASONING_BLOCKS:
            continue
        elif role == "tool":
            # A tool may return structured data. Send it as the JSON it is.
            return json.dumps(list(content), default=str)
        else:
            kind = block.get("type") if isinstance(block, Mapping) else type(block).__name__
            msg = (
                f"Oathbreaker models read text only, and this {role} message has a "
                f"{kind!r} part. Take images, audio and files out of the message."
            )
            raise UnsupportedByOathbreaker(msg)
    return "".join(parts)


def _reasoning(message: BaseMessage | None) -> str | None:
    """Return the reasoning text an earlier answer came with, if it kept any."""
    if not isinstance(message, AIMessage):
        return None
    kept = message.additional_kwargs.get("reasoning_content")
    if isinstance(kept, str) and kept:
        return kept
    if isinstance(message.content, list):
        parts = [
            block["reasoning"]
            for block in message.content
            if isinstance(block, Mapping)
            and block.get("type") == "reasoning"
            and isinstance(block.get("reasoning"), str)
        ]
        if parts:
            return "".join(parts)
    return None


def _arguments(raw: Any) -> str:
    """Return tool call arguments as the JSON object string the API requires.

    An answer cut off at the output limit can leave half-written arguments in
    the history. The API refuses those, which would block every later request
    in the conversation, so they are sent as an empty object.
    """
    if isinstance(raw, Mapping):
        return json.dumps(dict(raw))
    if isinstance(raw, str):
        try:
            if isinstance(json.loads(raw), dict):
                return raw
        except ValueError:
            pass
    return "{}"


class _CallIds:
    """Rewrite tool call ids the API would refuse.

    The API takes ids of 1 to 128 letters, digits, `_` and `-`, and each id may
    be used once in a conversation. A history that came from another provider
    can break both rules, so an id is rewritten the same way on the assistant
    message that makes the call and on the tool message that answers it.
    """

    def __init__(self) -> None:
        self._used: set[str] = set()
        self._waiting: dict[str, list[str]] = {}

    def call(self, original: Any) -> str:
        text = original if isinstance(original, str) else ""
        clean = re.sub(r"[^A-Za-z0-9_-]", "_", text)[:128] or "call"
        candidate, attempt = clean, 1
        while candidate in self._used:
            attempt += 1
            suffix = f"_{attempt}"
            candidate = clean[: 128 - len(suffix)] + suffix
        self._used.add(candidate)
        self._waiting.setdefault(text, []).append(candidate)
        return candidate

    def result(self, original: Any) -> str:
        text = original if isinstance(original, str) else ""
        waiting = self._waiting.get(text)
        if waiting:
            return waiting.pop(0)
        if _TOOL_CALL_ID.match(text):
            return text
        return re.sub(r"[^A-Za-z0-9_-]", "_", text)[:128] or "call"


def shape_messages(
    message_dicts: Sequence[Mapping[str, Any]],
    originals: Sequence[BaseMessage],
) -> list[dict[str, Any]]:
    """Rebuild each message with only the fields the API takes.

    Args:
        message_dicts: The messages as LangChain's OpenAI conversion wrote them.
        originals: The LangChain messages they were written from, in order.

    Returns:
        Messages with a role, text content and, where they apply, `tool_calls`,
        `tool_call_id` and, on a message that calls tools, `reasoning_content`.

    Raises:
        UnsupportedByOathbreaker: For a role or a content type the API has none of.
    """
    ids = _CallIds()
    shaped: list[dict[str, Any]] = []
    for index, source in enumerate(message_dicts):
        original = originals[index] if index < len(originals) else None
        role = source.get("role")
        if role == "developer":
            role = "system"
        if role == "function" or source.get("function_call") is not None:
            msg = (
                "Oathbreaker supports tool calling with `tools`, not the older "
                "`functions` format. Use `bind_tools` and tool messages."
            )
            raise UnsupportedByOathbreaker(msg)
        if role not in _ROLES:
            msg = (
                "Oathbreaker accepts system, user, assistant and tool messages. "
                f"Got a message with the role {role!r}."
            )
            raise UnsupportedByOathbreaker(msg)
        content = _text(source.get("content"), role=role)
        message: dict[str, Any] = {"role": role, "content": content or ""}
        if role == "assistant":
            calls = source.get("tool_calls")
            if calls:
                message["tool_calls"] = [
                    {
                        "id": ids.call(call.get("id")),
                        "type": "function",
                        "function": {
                            "name": (call.get("function") or {}).get("name"),
                            "arguments": _arguments((call.get("function") or {}).get("arguments")),
                        },
                    }
                    for call in calls
                ]
                message["content"] = content or None
                reasoning = _reasoning(original)
                if reasoning:
                    # The API asks for the reasoning behind a tool call to be
                    # sent back with it. Reasoning behind a plain answer is not
                    # sent again: it would be charged as input on every turn.
                    message["reasoning_content"] = reasoning
        elif role == "tool":
            message["tool_call_id"] = ids.result(source.get("tool_call_id"))
        shaped.append(message)
    return shaped


def _shape_tools(tools: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the tools as plain function definitions, and the names sent without strict."""
    shaped: list[dict[str, Any]] = []
    not_strict: list[str] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, Mapping) else None
        if (
            not isinstance(tool, Mapping)
            or tool.get("type") != "function"
            or not isinstance(function, Mapping)
        ):
            kind = tool.get("type") if isinstance(tool, Mapping) else type(tool).__name__
            msg = (
                f"Oathbreaker supports function tools only, and got a tool of type {kind!r}. "
                "Hosted tools such as web search are not offered."
            )
            raise UnsupportedByOathbreaker(msg)
        definition = {
            key: function[key]
            for key in ("name", "description", "parameters")
            if function.get(key) is not None
        }
        if function.get("strict") is True:
            not_strict.append(str(function.get("name")))
        elif function.get("strict") is False:
            definition["strict"] = False
        shaped.append({"type": "function", "function": definition})
    return shaped, not_strict


def _fit(text: str, limit: int) -> str:
    """Shorten `text` to at most `limit` bytes of UTF-8."""
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def response_format_for(schema: Any, *, strict: bool | None = None) -> dict[str, Any]:
    """Build a `response_format` the API accepts.

    Args:
        schema: A Pydantic class, a `TypedDict`, a JSON Schema, or a ready-made
            `response_format` (`{"type": "json_object"}` or a `json_schema` one).
        strict: Sent with a `json_schema` format when it is not `None`. The API
            passes it on to the model provider and does not check the answer.

    Returns:
        `{"type": "json_object"}`, or a `json_schema` format with a name and a schema.
    """
    if isinstance(schema, Mapping) and schema.get("type") == "json_object":
        return {"type": "json_object"}
    if (
        isinstance(schema, Mapping)
        and schema.get("type") == "json_schema"
        and isinstance(schema.get("json_schema"), Mapping)
    ):
        spec: dict[str, Any] = dict(schema["json_schema"])
    elif (
        isinstance(schema, Mapping)
        and isinstance(schema.get("name"), str)
        and isinstance(schema.get("schema"), Mapping)
    ):
        spec = dict(schema)
    else:
        function = convert_to_openai_function(schema, strict=strict)
        spec = {
            "name": function.get("name"),
            "description": function.get("description"),
            "schema": function.get("parameters") or {"type": "object", "properties": {}},
        }
    if strict is not None:
        spec["strict"] = strict
    name = str(spec.get("name") or "response")
    if not _NAME.match(name):
        name = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64] or "response"
    shaped: dict[str, Any] = {"name": name, "schema": spec.get("schema")}
    if isinstance(spec.get("description"), str) and spec["description"]:
        shaped["description"] = _fit(spec["description"], _DESCRIPTION_BYTES)
    if isinstance(spec.get("strict"), bool):
        shaped["strict"] = spec["strict"]
    return {"type": "json_schema", "json_schema": shaped}


def shape_payload(
    payload: Mapping[str, Any],
    originals: Sequence[BaseMessage],
) -> dict[str, Any]:
    """Return the request with only what Oathbreaker's API accepts.

    Args:
        payload: The request LangChain built for an OpenAI-style endpoint.
        originals: The LangChain messages in the request, in order.

    Returns:
        Arguments for `client.chat.completions.create`. `stop` is taken out:
        the API has no stop sequences, so the caller applies them to the answer.
        `response_format` is passed in `extra_body`, which puts it in the request
        body unchanged and keeps the OpenAI SDK from requiring strict tools.

    Raises:
        UnsupportedByOathbreaker: When a setting would change the shape of the
            answer (`n` above 1, `logprobs`, the `functions` format), or the
            request uses a message or tool type the API has none of.
    """
    fields = dict(payload)
    extra_body = fields.pop("extra_body", None)
    if isinstance(extra_body, Mapping):
        # The SDK merges `extra_body` into the request body, so its keys are
        # request fields like any other.
        for key, value in extra_body.items():
            fields.setdefault(key, value)

    reasoning = fields.pop("reasoning", None)
    if (
        isinstance(reasoning, Mapping)
        and reasoning.get("effort")
        and not fields.get("reasoning_effort")
    ):
        fields["reasoning_effort"] = reasoning["effort"]

    shaped: dict[str, Any] = {}
    left_out: list[str] = []
    for key, value in fields.items():
        if value is None or key == "messages":
            continue
        if key in ALLOWED_FIELDS or key in _CLIENT_OPTIONS:
            shaped[key] = value
        elif key == "stop" or key in _BOOKKEEPING:
            continue
        elif key == "n":
            if value != 1:
                msg = "Oathbreaker returns one answer per request, so `n` must be 1."
                raise UnsupportedByOathbreaker(msg)
        elif key in ("logprobs", "top_logprobs"):
            if value:
                msg = f"Oathbreaker does not return log probabilities. Remove `{key}`."
                raise UnsupportedByOathbreaker(msg)
        elif key in ("functions", "function_call"):
            msg = (
                "Oathbreaker supports tool calling with `tools`, not the older "
                f"`functions` format. Use `bind_tools` instead of `{key}`."
            )
            raise UnsupportedByOathbreaker(msg)
        else:
            left_out.append(key)

    if left_out:
        names = ", ".join(f"`{name}`" for name in sorted(left_out))
        _warn(
            f"Oathbreaker's API does not take {names}, so it was left out of the "
            "request. The fields it takes are listed at https://oathbreaker.ai/docs#requests"
        )

    if "max_tokens" in shaped and "max_completion_tokens" in shaped:
        # The API takes one output budget. With two, the smaller keeps both promises.
        both = (shaped["max_tokens"], shaped.pop("max_completion_tokens"))
        shaped["max_tokens"] = min(both) if all(isinstance(v, int) for v in both) else both[0]

    if shaped.get("tools"):
        shaped["tools"], not_strict = _shape_tools(shaped["tools"])
        if not_strict and "response_format" not in shaped:
            names = ", ".join(f"`{name}`" for name in not_strict)
            _warn(
                f"Oathbreaker does not enforce strict tool schemas, so {names} was "
                "sent without `strict`. Check tool arguments in your own code."
            )
    else:
        # Nothing to call, so nothing to choose between.
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            shaped.pop(key, None)
    if shaped.get("tool_choice") == "any":
        shaped["tool_choice"] = "required"

    if not shaped.get("stream"):
        # The API takes `stream_options` only with `stream: true`.
        shaped.pop("stream_options", None)

    if "response_format" in shaped:
        shaped["extra_body"] = {
            "response_format": response_format_for(shaped.pop("response_format"))
        }

    shaped["messages"] = shape_messages(payload.get("messages") or [], originals)
    return shaped
