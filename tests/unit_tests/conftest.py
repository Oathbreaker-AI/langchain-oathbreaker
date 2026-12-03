"""Fixtures for the unit tests. Nothing here leaves this computer."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from langchain_oathbreaker import ChatOathbreaker
from tests.unit_tests.mock_api import MockApi

# Settings a developer may have exported. A test must not pick them up, and
# must not send a real key or a trace anywhere.
_ENVIRONMENT = (
    "OATHBREAKER_API_KEY",
    "OATHBREAKER_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_ADMIN_KEY",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION",
    "OPENAI_PROJECT_ID",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_PROXY",
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_GATEWAY",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def api() -> Iterator[MockApi]:
    """A local stand-in for the API that records what it receives."""
    server = MockApi().start()
    yield server
    server.stop()


@pytest.fixture
def model(api: MockApi) -> ChatOathbreaker:
    """A chat model that talks to the stand-in."""
    return ChatOathbreaker(model="oathbreaker-glm-5.3", api_key=api.key, base_url=api.base_url)
