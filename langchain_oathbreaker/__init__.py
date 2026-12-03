"""LangChain integration for Oathbreaker AI (https://oathbreaker.ai)."""

from langchain_oathbreaker._version import __version__
from langchain_oathbreaker.chat_models import (
    ChatOathbreaker,
    IncompleteToolCallError,
    OathbreakerContextOverflowError,
    OathbreakerWarning,
    UnsupportedByOathbreaker,
)

__all__ = [
    "ChatOathbreaker",
    "IncompleteToolCallError",
    "OathbreakerContextOverflowError",
    "OathbreakerWarning",
    "UnsupportedByOathbreaker",
    "__version__",
]
