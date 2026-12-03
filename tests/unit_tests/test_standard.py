"""LangChain's standard unit tests for chat models."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_oathbreaker import ChatOathbreaker


class TestChatOathbreakerStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatOathbreaker

    @property
    def chat_model_params(self) -> dict[str, Any]:
        return {"model": "oathbreaker-glm-5.3", "api_key": "test-key"}

    @property
    def supports_json_mode(self) -> bool:
        return True

    @property
    def init_from_env_params(self) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        return (
            {
                "OATHBREAKER_API_KEY": "test-key",
                "OATHBREAKER_BASE_URL": "https://example.test/v1",
            },
            {"model": "oathbreaker-glm-5.3"},
            {"api_key": "test-key", "api_base": "https://example.test/v1"},
        )
