"""A local stand-in for the Oathbreaker API.

It listens on 127.0.0.1, costs nothing, and refuses what the API reference
(https://oathbreaker.ai/docs#requests) says the API refuses. A request this
package builds wrongly fails here, with the kind of error the API would give,
instead of in production. Its answers are scripted: they say nothing about how
the real models behave.

What the last user message says decides the answer:

- `Reply with exactly: X` answers `X`.
- `[[tool]]` calls the first tool. `[[two]]` calls the first tool twice.
- `[[length]]` ends with `finish_reason: length` and no text.
- `[[cut]]` calls the first tool but reaches the output limit in the middle of
  the arguments (`finish_reason: length`).
- `[[interrupted]]` starts a streamed answer and then fails inside the stream.
- `[[context]]` is refused as too long (`context_limit`), and `[[large]]` as
  too large a request body (`body_too_large`).
- `[[down]]` fails with HTTP 503.
- Anything else answers `OK: ` and the message.

A tool choice that requires a tool gets a tool call, a `response_format` gets
JSON, and a tool result gets `Tool result received: ` and the result.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

KEY = "test-key-for-the-local-stand-in"
NO_CREDIT_KEY = "test-key-without-credit"
RATE_LIMITED_KEY = "test-key-over-the-rate-limit"

MODELS = {
    "oathbreaker-glm-5.3": ("Oathbreaker — GLM-5.3 Abliterated", 1_048_576, 32_768),
    "oathbreaker-glm-5.4": ("Oathbreaker — GLM-5.4 Abliterated", 1_048_576, 32_768),
    "oathbreaker-glm-5.3-flash": (
        "Oathbreaker Flash — GLM-5.3 Flash Abliterated",
        1_048_576,
        32_768,
    ),
    "oathbreaker-deepseek-v4.1-flash": (
        "Oathbreaker DeepSeek — V4.1 Flash Abliterated",
        1_048_576,
        32_768,
    ),
    "oathbreaker-deepseek-v4.1-flash-fast": (
        "Oathbreaker DeepSeek Fast — V4.1 Flash 1017 Abliterated",
        1_048_576,
        32_768,
    ),
    "oathbreaker-deepseek-v4.1-flash-1214": (
        "Oathbreaker DeepSeek — V4.1 Flash 1214 Abliterated",
        1_048_576,
        32_768,
    ),
    "oathbreaker-kimi-k3.1-pro": ("Oathbreaker Kimi — K3.1 Pro Abliterated", 524_288, 24_576),
    "oathbreaker-qwen4-35b-a3b": ("Oathbreaker Qwen4 — 35B-A3B Abliterated", 524_288, 24_576),
    "oathbreaker-hy4.1-flash": ("Oathbreaker Hy — Hy4.1 Flash Abliterated", 356_882, 32_768),
    "oathbreaker-muse-glimmer-1.5": (
        "Oathbreaker Muse — Muse Glimmer 1.5 Abliterated",
        131_072,
        20_480,
    ),
}

REQUEST_FIELDS = {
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
MESSAGE_FIELDS = {
    "system": {"role", "content"},
    "user": {"role", "content"},
    "assistant": {"role", "content", "tool_calls", "reasoning_content", "reasoning"},
    "tool": {"role", "content", "tool_call_id"},
}
EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
CALL_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
REASONING = "Working out the answer."


class Refused(Exception):
    """The request is one the API refuses."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


BAD_KEY = Refused(401, "invalid_api_key", "Provide a valid Oathbreaker API key.")


def _unsupported(found: Any, allowed: set[str]) -> None:
    for name in found:
        if name not in allowed:
            raise Refused(
                400, "invalid_request", f"The request contains an unsupported field: {name}."
            )


def _check_content(message: dict[str, Any]) -> None:
    content = message.get("content")
    if isinstance(content, str):
        return
    if content is None and message.get("role") == "assistant" and message.get("tool_calls"):
        return
    if isinstance(content, list) and content:
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise Refused(400, "invalid_request", "Only text content is supported.")
            _unsupported(part, {"type", "text"})
            if not isinstance(part.get("text"), str):
                raise Refused(400, "invalid_request", "Text content must be a string.")
        return
    raise Refused(400, "invalid_request", "Message content must be text.")


def _check_messages(messages: Any) -> None:
    if not isinstance(messages, list) or not messages:
        raise Refused(400, "invalid_request", "Provide at least one message.")
    waiting: set[str] = set()
    used: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in MESSAGE_FIELDS:
            raise Refused(400, "invalid_request", "Invalid message.")
        role = message["role"]
        _unsupported(message, MESSAGE_FIELDS[role])
        _check_content(message)
        if role == "tool":
            if message.get("tool_call_id") not in waiting:
                raise Refused(
                    400, "invalid_tools", "Tool results must match an unanswered function call."
                )
            waiting.discard(message["tool_call_id"])
            continue
        if waiting:
            raise Refused(
                400,
                "invalid_tools",
                "Return a result for every function call before continuing the conversation.",
            )
        for key in ("reasoning_content", "reasoning"):
            if message.get(key) is not None and not isinstance(message[key], str):
                raise Refused(400, "invalid_request", f"{key} must be text.")
        if "tool_calls" not in message:
            continue
        calls = message["tool_calls"]
        if not isinstance(calls, list) or not 1 <= len(calls) <= 8:
            raise Refused(400, "invalid_tools", "Provide between 1 and 8 function calls.")
        for call in calls:
            _check_call(call)
            if call["id"] in used:
                raise Refused(
                    400, "invalid_tools", "Function call IDs cannot be reused in a conversation."
                )
            used.add(call["id"])
            waiting.add(call["id"])


def _check_call(call: Any) -> None:
    if not isinstance(call, dict):
        raise Refused(400, "invalid_tools", "Invalid function call.")
    _unsupported(call, {"id", "type", "function"})
    function = call.get("function")
    if (
        not isinstance(call.get("id"), str)
        or not CALL_ID.match(call["id"])
        or call.get("type") != "function"
        or not isinstance(function, dict)
    ):
        raise Refused(400, "invalid_tools", "Invalid or duplicate function call ID.")
    _unsupported(function, {"name", "arguments"})
    if not isinstance(function.get("name"), str) or not function["name"]:
        raise Refused(400, "invalid_tools", "A function call needs a name.")
    try:
        arguments = json.loads(function.get("arguments"))
    except (TypeError, ValueError):
        raise Refused(400, "invalid_tools", "Function arguments are not valid JSON.") from None
    if not isinstance(arguments, dict):
        raise Refused(400, "invalid_tools", "Function arguments must be a JSON object.")


def _check_tools(body: dict[str, Any]) -> None:
    tools = body.get("tools")
    names: set[str] = set()
    if "tools" in body:
        if not isinstance(tools, list) or not tools or len(tools) > 128:
            raise Refused(400, "invalid_tools", "Provide between 1 and 128 function tools.")
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if (
                not isinstance(tool, dict)
                or tool.get("type") != "function"
                or not isinstance(function, dict)
            ):
                raise Refused(400, "invalid_tools", "Only function tools are supported.")
            _unsupported(tool, {"type", "function"})
            _unsupported(function, {"name", "description", "parameters", "strict"})
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise Refused(400, "invalid_tools", "A function tool needs a name.")
            if "strict" in function and not isinstance(function["strict"], bool):
                raise Refused(400, "invalid_tools", "strict must be a boolean.")
            if function.get("strict") is True:
                raise Refused(
                    400, "invalid_tools", "Strict tool schema enforcement is not supported."
                )
            names.add(function["name"])
    if "tool_choice" not in body:
        return
    choice = body["tool_choice"]
    named = choice.get("function", {}).get("name") if isinstance(choice, dict) else None
    if not (choice in ("auto", "none", "required") or (isinstance(choice, dict) and named)):
        raise Refused(400, "invalid_tools", "Invalid tool_choice.")
    if not names or (named and named not in names):
        raise Refused(400, "invalid_tools", "tool_choice must reference supplied tools.")


def _check_response_format(value: Any) -> None:
    problem = Refused(
        400,
        "invalid_request",
        "Invalid response_format. Use json_object or a json_schema with name and schema.",
    )
    if value == {"type": "json_object"}:
        return
    if (
        not isinstance(value, dict)
        or value.get("type") != "json_schema"
        or set(value) != {"type", "json_schema"}
    ):
        raise problem
    spec = value["json_schema"]
    if (
        not isinstance(spec, dict)
        or set(spec) - {"name", "schema", "strict", "description"}
        or not isinstance(spec.get("name"), str)
        or not spec["name"].replace("_", "").replace("-", "").isalnum()
        or len(spec["name"]) > 64
        or not isinstance(spec.get("schema"), dict)
        or not isinstance(spec.get("strict", False), bool)
        or len(str(spec.get("description", "")).encode()) > 1024
    ):
        raise problem


def check(body: Any) -> None:
    """Raise `Refused` for a request the API reference says the API refuses."""
    if not isinstance(body, dict):
        raise Refused(400, "invalid_request", "Provide a JSON object.")
    _unsupported(body, REQUEST_FIELDS)
    if body.get("model") not in MODELS:
        raise Refused(400, "unknown_model", "Use a model from GET /v1/models.")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise Refused(
            400, "invalid_request", "Use either max_tokens or max_completion_tokens, not both."
        )
    for key in ("max_tokens", "max_completion_tokens"):
        if key in body and (
            not isinstance(body[key], int) or isinstance(body[key], bool) or body[key] < 1
        ):
            raise Refused(400, "invalid_request", f"{key} must be a positive integer.")
    for key, top in (("temperature", 2), ("top_p", 1)):
        value = body.get(key)
        if key in body and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= top
        ):
            raise Refused(400, "invalid_request", f"{key} must be between 0 and {top}.")
    if "stream" in body and not isinstance(body["stream"], bool):
        raise Refused(400, "invalid_request", "stream must be a boolean.")
    if "stream_options" in body:
        options = body["stream_options"]
        if body.get("stream") is not True or not isinstance(options, dict):
            raise Refused(400, "invalid_request", "stream_options requires stream: true.")
        _unsupported(options, {"include_usage"})
    if "reasoning_effort" in body and body["reasoning_effort"] not in EFFORTS:
        raise Refused(400, "invalid_request", "Invalid value for reasoning_effort.")
    if "parallel_tool_calls" in body and not isinstance(body["parallel_tool_calls"], bool):
        raise Refused(400, "invalid_request", "parallel_tool_calls must be a boolean.")
    _check_tools(body)
    if "response_format" in body:
        _check_response_format(body["response_format"])
    _check_messages(body.get("messages"))


def sample(schema: Any) -> Any:
    """Make a value that fits a JSON Schema well enough for a scripted answer."""
    if not isinstance(schema, dict):
        return "test"
    if schema.get("enum"):
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    for key in ("anyOf", "oneOf"):
        options = [option for option in schema.get(key, []) if option.get("type") != "null"]
        if options:
            return sample(options[0])
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((item for item in kind if item != "null"), "string")
    if kind == "object" or "properties" in schema:
        return {name: sample(value) for name, value in schema.get("properties", {}).items()}
    if kind == "array":
        return [sample(schema.get("items", {}))]
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.5
    if kind == "boolean":
        return True
    return "test"


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content or ""


@dataclass
class Answer:
    """The scripted answer to one request."""

    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    interrupted: bool = False
    """The stream fails after it has started."""


def answer(body: dict[str, Any]) -> Answer:
    """Script the answer to a request that passed `check`."""
    messages = body["messages"]
    last = messages[-1]
    said = next((_text(m.get("content")) for m in reversed(messages) if m["role"] == "user"), "")
    if "[[context]]" in said:
        raise Refused(
            400,
            "context_limit",
            "This request exceeds the maximum context length for this model.",
        )
    if "[[large]]" in said:
        raise Refused(413, "body_too_large", "Request body is too large.")
    if "[[down]]" in said:
        raise Refused(503, "model_unavailable", "The model is temporarily unavailable.")
    if last["role"] == "tool":
        return Answer(f"Tool result received: {_text(last.get('content'))}")
    if "[[length]]" in said:
        return Answer("", finish_reason="length")
    if "[[interrupted]]" in said:
        return Answer("This answer never ends.", interrupted=True)

    tools = body.get("tools") or []
    if "[[cut]]" in said and tools:
        function = tools[0]["function"]
        whole = json.dumps(sample(function.get("parameters") or {"type": "object"}))
        cut = {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": function["name"], "arguments": whole[: max(1, len(whole) // 2)]},
        }
        return Answer(None, [cut], "length")
    choice = body.get("tool_choice")
    named = choice["function"]["name"] if isinstance(choice, dict) else None
    count = (
        2 if "[[two]]" in said else 1 if "[[tool]]" in said or named or choice == "required" else 0
    )
    if tools and count and choice != "none":
        function = next(
            (tool["function"] for tool in tools if tool["function"]["name"] == named),
            tools[0]["function"],
        )
        calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": function["name"],
                    "arguments": json.dumps(
                        sample(function.get("parameters") or {"type": "object"})
                    ),
                },
            }
            for _ in range(count)
        ]
        return Answer(None, calls, "tool_calls")

    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema":
        return Answer(json.dumps(sample(response_format["json_schema"]["schema"])))
    if response_format.get("type") == "json_object":
        return Answer(json.dumps({"answer": "ok"}))
    marker = "Reply with exactly: "
    if marker in said:
        return Answer(said.split(marker, 1)[1])
    return Answer(f"OK: {said}")


def _usage(body: dict[str, Any], reply: Answer) -> dict[str, Any]:
    prompt = max(1, len(json.dumps(body["messages"])) // 4)
    written = len(reply.content or "") + sum(
        len(call["function"]["arguments"]) for call in reply.tool_calls
    )
    reasoning = len(REASONING) // 4
    completion = reasoning + max(1, written // 4)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


@dataclass
class Recorded:
    """One request the stand-in received."""

    method: str
    path: str
    headers: dict[str, str]
    body: Any


class _Handler(BaseHTTPRequestHandler):
    server: MockApi

    def log_message(self, *args: Any) -> None:
        """Keep test output quiet."""

    def _send(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, problem: Refused, headers: dict[str, str] | None = None) -> None:
        kind = "invalid_request_error" if problem.status < 500 else "server_error"
        error = {
            "type": kind,
            "code": problem.code,
            "message": problem.message,
            "request_id": str(uuid.uuid4()),
        }
        self._send(problem.status, {"error": error}, headers)

    def _record(self, body: Any) -> None:
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.requests.append(Recorded(self.command, self.path, headers, body))

    def do_GET(self) -> None:
        self._record(None)
        if self.path != "/v1/models":
            self._refuse(Refused(404, "unsupported_endpoint", "This endpoint is not offered."))
            return
        # The list needs no key. A key that is sent must be valid.
        key = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        if key and key not in (KEY, NO_CREDIT_KEY, RATE_LIMITED_KEY):
            self._refuse(BAD_KEY)
            return
        data = [
            {
                "id": model,
                "object": "model",
                "owned_by": "oathbreaker",
                "name": name,
                "context_length": context,
                "max_output_tokens": output,
            }
            for model, (name, context, output) in MODELS.items()
        ]
        self._send(200, {"object": "list", "data": data})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            body = None
        self._record(body)
        if self.path != "/v1/chat/completions":
            self._refuse(Refused(404, "unsupported_endpoint", "This endpoint is not offered."))
            return
        key = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        try:
            if key == NO_CREDIT_KEY:
                raise Refused(402, "insufficient_credit", "Add credit to continue.")
            if key == RATE_LIMITED_KEY:
                self._refuse(
                    Refused(429, "request_limit", "Too many requests. Try again shortly."),
                    {"Retry-After": "1", "x-should-retry": "false"},
                )
                return
            if key != KEY:
                raise BAD_KEY
            check(body)
            reply = answer(body)
        except Refused as problem:
            self._refuse(problem)
            return
        if body.get("stream"):
            self._stream(body, reply)
        else:
            message: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if reply.tool_calls:
                message["tool_calls"] = reply.tool_calls
            message["reasoning_content"] = REASONING
            self._send(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4()}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": reply.finish_reason}
                    ],
                    "usage": _usage(body, reply),
                },
            )

    def _stream(self, body: dict[str, Any], reply: Answer) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        base = {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": body["model"],
        }

        def send(delta: dict[str, Any] | None, finish: str | None = None, **extra: Any) -> None:
            choices = (
                [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
            )
            self.wfile.write(
                b"data: " + json.dumps({**base, "choices": choices, **extra}).encode() + b"\n\n"
            )
            self.wfile.flush()

        send({"role": "assistant", "content": ""})
        half = len(REASONING) // 2
        send({"reasoning_content": REASONING[:half]})
        send({"reasoning_content": REASONING[half:]})
        for index, call in enumerate(reply.tool_calls):
            function = call["function"]
            start = {"name": function["name"], "arguments": ""}
            send(
                {
                    "tool_calls": [
                        {"index": index, "id": call["id"], "type": "function", "function": start}
                    ]
                }
            )
            arguments = function["arguments"]
            for at in range(0, len(arguments), 7):
                piece = {"arguments": arguments[at : at + 7]}
                send({"tool_calls": [{"index": index, "function": piece}]})
        text = reply.content or ""
        if reply.interrupted:
            send({"content": text[:5]})
            error = {
                "type": "server_error",
                "code": "response_interrupted",
                "message": "The response was interrupted.",
                "request_id": str(uuid.uuid4()),
            }
            self.wfile.write(b"data: " + json.dumps({"error": error}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        for at in range(0, len(text), 3):
            send({"content": text[at : at + 3]})
        send({}, reply.finish_reason)
        send(None, usage=_usage(body, reply))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class MockApi(ThreadingHTTPServer):
    """The stand-in server. `requests` holds what it received, oldest first."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[Recorded] = []
        self.key = KEY
        self.base_url = f"http://127.0.0.1:{self.server_address[1]}/v1"
        self._thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    def start(self) -> MockApi:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    @property
    def last(self) -> Recorded:
        """The newest request."""
        return self.requests[-1]

    @property
    def completions(self) -> list[Any]:
        """The bodies of the chat completion requests received, oldest first."""
        return [r.body for r in self.requests if r.path == "/v1/chat/completions"]
