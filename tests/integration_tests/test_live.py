"""A few real requests, one per feature, on the cheapest model.

Each test sends one or two small requests and spends a fraction of a cent.
They are skipped unless `OATHBREAKER_API_KEY` is set. Set
`OATHBREAKER_TEST_MODEL` to run them on another model.
"""

from __future__ import annotations

import os

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from langchain_oathbreaker import ChatOathbreaker

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("OATHBREAKER_API_KEY"), reason="OATHBREAKER_API_KEY is not set"
    ),
]

MODEL = os.environ.get("OATHBREAKER_TEST_MODEL", "oathbreaker-glm-5.3-flash")


@pytest.fixture
def model() -> ChatOathbreaker:
    # Reasoning shares the output budget, so it is not set tight.
    return ChatOathbreaker(model=MODEL, max_tokens=2048, reasoning_effort="low")


@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"It is 21 degrees and sunny in {city}."


class Capital(BaseModel):
    """The capital of a country."""

    country: str = Field(description="The country asked about")
    capital: str = Field(description="Its capital city")


def test_invoke(model: ChatOathbreaker) -> None:
    message = model.invoke("Reply with exactly: Oathbreaker connected.")
    assert "Oathbreaker connected" in message.text
    assert message.response_metadata["finish_reason"] == "stop"
    assert message.response_metadata["model_provider"] == "oathbreaker"
    assert message.usage_metadata is not None
    assert message.usage_metadata["total_tokens"] > 0


def test_stream(model: ChatOathbreaker) -> None:
    whole = None
    for chunk in model.stream("Count from 1 to 5, separated by spaces."):
        whole = chunk if whole is None else whole + chunk
    assert whole is not None
    assert "3" in whole.text
    assert whole.usage_metadata is not None
    assert whole.usage_metadata["total_tokens"] > 0


def test_a_tool_conversation(model: ChatOathbreaker) -> None:
    with_tools = model.bind_tools([get_weather])
    question = HumanMessage("What is the weather in Lisbon? Use the tool.")
    asked = with_tools.invoke([question])
    assert [call["name"] for call in asked.tool_calls] == ["get_weather"]
    result = get_weather.invoke(asked.tool_calls[0])
    answer = with_tools.invoke([question, asked, result])
    assert "21" in answer.text


def test_structured_output(model: ChatOathbreaker) -> None:
    result = model.with_structured_output(Capital).invoke("What is the capital of Portugal?")
    assert isinstance(result, Capital)
    assert "lisbon" in result.capital.lower()


def test_a_named_message_and_a_stop_sequence(model: ChatOathbreaker) -> None:
    question = HumanMessage("Write the letters A B C D E, separated by spaces.", name="ada")
    with pytest.warns(UserWarning, match="stop sequences"):
        message = model.invoke([question], stop=["D"])
    assert "D" not in message.text
    assert "A" in message.text
