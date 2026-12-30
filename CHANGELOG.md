# Changelog

## 0.1.6 (2026-12-30)

- Adds `oathbreaker-muse-glimmer-1.5` (Muse Glimmer 1.5 Abliterated) to the model table: 131,072-token context and 20,480 max output, as `GET /v1/models` reports.

## 0.1.5 (2026-12-29)

- Adds `oathbreaker-hy4.1-flash` (Hy4.1 Flash Abliterated) to the model table: 356,882-token context and 32,768 max output, as `GET /v1/models` reports.

## 0.1.4 (2026-12-26)

- `oathbreaker-deepseek-v4.1-flash`, `oathbreaker-deepseek-v4.1-flash-fast` and `oathbreaker-deepseek-v4.1-flash-1214`: 1,048,576-token context (were 524,288), as `GET /v1/models` reports.

## 0.1.3 (2026-12-23)

- Adds `oathbreaker-glm-5.4` (GLM-5.4 Abliterated) to the model table: 1,048,576-token context and 32,768 max output, as `GET /v1/models` reports.
- Context windows follow the native-context rollout of December 17, 2026: `oathbreaker-glm-5.3` and `oathbreaker-glm-5.3-flash` 1,048,576 tokens (were 131,072); `oathbreaker-deepseek-v4.1-flash` and `oathbreaker-deepseek-v4.1-flash-1214` 524,288 (were 262,144); `oathbreaker-deepseek-v4.1-flash-fast` and `oathbreaker-qwen4-35b-a3b` 524,288 (were 65,536), as `GET /v1/models` reports. Kimi K3.1 Pro stays at 524,288.

## 0.1.2 (2026-12-17)

- `oathbreaker-deepseek-v4.1-flash`: 262,144-token context (was 65,536), and the model list now names it "Oathbreaker DeepSeek — V4.1 Flash Abliterated".
- Adds `oathbreaker-deepseek-v4.1-flash-1214` (DeepSeek V4.1 Flash 1214 Abliterated) to the model table: 262,144-token context and 32,768 max output, as `GET /v1/models` reports.
- The profile no longer gives a default reasoning effort. With `reasoning_effort` left out, GLM-5.3 and Kimi K3.1 Pro now run at high effort on a request without tools and at low effort on an agent request, and the other models use their own default, so no model has one fixed default to report.

## 0.1.1 (2026-12-05)

- Adds `oathbreaker-qwen4-35b-a3b` (Qwen4-35B-A3B Abliterated) to the model table: 65,536-token context, 24,576 max output, `low` reasoning by default, as `GET /v1/models` reports.

## 0.1.0 (2026-12-03)

First release.

- `ChatOathbreaker`, a LangChain chat model for the Oathbreaker AI API: invoke, stream, async, batch, tool calling, structured output and reasoning.
- Requests carry only the fields the API accepts. Message names and bookkeeping fields are left out; sampling fields the API does not list are left out with a warning; settings that would change the shape of the answer raise `UnsupportedByOathbreaker` before anything is sent.
- Stop sequences are applied to the answer after it arrives, because the API has none.
- The model's reasoning text is kept in `additional_kwargs["reasoning_content"]` and sent back with tool calls.
- Only `OATHBREAKER_API_KEY` and `OATHBREAKER_BASE_URL` are read. Nothing from an OpenAI setup in the environment is sent to Oathbreaker.
- A request that is too long for the model raises LangChain's `ContextOverflowError`.
- An answer that reaches its output limit in the middle of a tool call raises `IncompleteToolCallError`, so that no agent runs a half-written call.
