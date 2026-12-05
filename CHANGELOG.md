# Changelog

## 0.1.1 (2026-12-05)

- Adds `oathbreaker-qwen4-35b-a3b` (Qwen4-35B-A3B Abliterated) to the model table: 32,768-token context, 24,576 max output, `low` reasoning by default, as `GET /v1/models` reports.

## 0.1.0 (2026-12-03)

First release.

- `ChatOathbreaker`, a LangChain chat model for the Oathbreaker AI API: invoke, stream, async, batch, tool calling, structured output and reasoning.
- Requests carry only the fields the API accepts. Message names and bookkeeping fields are left out; sampling fields the API does not list are left out with a warning; settings that would change the shape of the answer raise `UnsupportedByOathbreaker` before anything is sent.
- Stop sequences are applied to the answer after it arrives, because the API has none.
- The model's reasoning text is kept in `additional_kwargs["reasoning_content"]` and sent back with tool calls.
- Only `OATHBREAKER_API_KEY` and `OATHBREAKER_BASE_URL` are read. Nothing from an OpenAI setup in the environment is sent to Oathbreaker.
- A request that is too long for the model raises LangChain's `ContextOverflowError`.
- An answer that reaches its output limit in the middle of a tool call raises `IncompleteToolCallError`, so that no agent runs a half-written call.
