"""The model table in this package against the live model list.

`GET https://oathbreaker.ai/v1/models` needs no API key and costs nothing. If
this test fails, Oathbreaker has added, removed or changed a model and
`langchain_oathbreaker/_models.py` needs the same change.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from langchain_oathbreaker._models import _MODELS, API_BASE

pytestmark = pytest.mark.live


def test_the_model_table_matches_the_live_model_list() -> None:
    request = urllib.request.Request(
        f"{API_BASE}/models", headers={"User-Agent": "langchain-oathbreaker-tests"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        live = {
            model["id"]: (model["name"], model["context_length"], model["max_output_tokens"])
            for model in json.load(response)["data"]
        }
    ours = {
        model: (entry.name, entry.context_length, entry.max_output_tokens)
        for model, entry in _MODELS.items()
    }
    assert ours == live
