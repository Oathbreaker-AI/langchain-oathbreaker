"""LangChain's standard integration tests, run against the real API.

These send real requests and spend credit. They are skipped unless
`OATHBREAKER_API_KEY` is set.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_oathbreaker import ChatOathbreaker

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OATHBREAKER_API_KEY"), reason="OATHBREAKER_API_KEY is not set"
    ),
]

MODEL = os.environ.get("OATHBREAKER_TEST_MODEL", "oathbreaker-glm-5.3-flash")


class TestChatOathbreakerLive(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatOathbreaker

    @property
    def chat_model_params(self) -> dict[str, Any]:
        # Reasoning shares the output budget, so the budget is generous.
        return {"model": MODEL, "max_tokens": 4096, "reasoning_effort": "low"}

    @property
    def supports_json_mode(self) -> bool:
        return True

    @property
    def model_override_value(self) -> str:
        return "oathbreaker-glm-5.3"
