"""The models Oathbreaker serves, with the limits a client should plan with.

The names and limits are the ones `GET https://oathbreaker.ai/v1/models`
reports (`name`, `context_length` and `max_output_tokens`). That endpoint needs
no API key, and `tests/integration_tests/test_model_list.py` compares this
table with it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

API_BASE = "https://oathbreaker.ai/v1"


class _Model(NamedTuple):
    name: str
    context_length: int
    max_output_tokens: int
    # The reasoning effort the API uses when a request names none, if that is one
    # fixed level this package should report. `None` leaves it to the API, which
    # sets each model's default and can change it without a new release here.
    default_effort: str | None


_MODELS: dict[str, _Model] = {
    "oathbreaker-glm-5.3": _Model("Oathbreaker — GLM-5.3 Abliterated", 1_048_576, 32_768, None),
    "oathbreaker-glm-5.4": _Model("Oathbreaker — GLM-5.4 Abliterated", 1_048_576, 32_768, None),
    "oathbreaker-glm-5.3-flash": _Model(
        "Oathbreaker Flash — GLM-5.3 Flash Abliterated", 1_048_576, 32_768, None
    ),
    "oathbreaker-deepseek-v4.1-flash": _Model(
        "Oathbreaker DeepSeek — V4.1 Flash Abliterated", 1_048_576, 32_768, None
    ),
    "oathbreaker-deepseek-v4.1-flash-fast": _Model(
        "Oathbreaker DeepSeek Fast — V4.1 Flash 1017 Abliterated", 1_048_576, 32_768, None
    ),
    "oathbreaker-deepseek-v4.1-flash-1214": _Model(
        "Oathbreaker DeepSeek — V4.1 Flash 1214 Abliterated", 1_048_576, 32_768, None
    ),
    "oathbreaker-kimi-k3.1-pro": _Model(
        "Oathbreaker Kimi — K3.1 Pro Abliterated", 524_288, 24_576, None
    ),
    "oathbreaker-qwen4-35b-a3b": _Model(
        "Oathbreaker Qwen4 — 35B-A3B Abliterated", 524_288, 24_576, None
    ),
    "oathbreaker-hy4.1-flash": _Model(
        "Oathbreaker Hy — Hy4.1 Flash Abliterated", 356_882, 32_768, None
    ),
    "oathbreaker-muse-glimmer-1.5": _Model(
        "Oathbreaker Muse — Muse Glimmer 1.5 Abliterated", 131_072, 20_480, None
    ),
}

MODEL_IDS: tuple[str, ...] = tuple(_MODELS)

REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")


def model_profile(model: str) -> dict[str, Any] | None:
    """Return what LangChain should assume about `model`.

    Returns `None` for a model this release does not know, so a model added
    after it still works; LangChain then makes no assumptions about its limits.
    """
    entry = _MODELS.get(model)
    if entry is None:
        return None
    profile: dict[str, Any] = {
        "name": entry.name,
        "max_input_tokens": entry.context_length,
        "max_output_tokens": entry.max_output_tokens,
        "text_inputs": True,
        "image_inputs": False,
        "image_url_inputs": False,
        "pdf_inputs": False,
        "audio_inputs": False,
        "video_inputs": False,
        "image_tool_message": False,
        "pdf_tool_message": False,
        "attachment": False,
        "text_outputs": True,
        "image_outputs": False,
        "audio_outputs": False,
        "video_outputs": False,
        "reasoning_output": True,
        "reasoning_effort_levels": list(REASONING_EFFORTS),
        "tool_calling": True,
        "tool_choice": True,
        "tool_call_streaming": True,
        "temperature": True,
    }
    if entry.default_effort:
        profile["reasoning_effort_default"] = entry.default_effort
    return profile
