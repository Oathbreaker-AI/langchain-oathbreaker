"""Stop sequences are applied by this package, so they are tested closely."""

from __future__ import annotations

import random

import pytest

from langchain_oathbreaker._stop import StreamCutter, cut, stop_list


def test_stop_list_accepts_what_langchain_passes() -> None:
    assert stop_list(None) == ()
    assert stop_list([]) == ()
    assert stop_list("END") == ("END",)
    assert stop_list(["a", "", "b"]) == ("a", "b")


def test_cut_at_the_first_stop_sequence() -> None:
    assert cut("one two three", ("two",)) == ("one ", True)
    assert cut("one two three", ("three", "two")) == ("one ", True)
    assert cut("one two three", ("four",)) == ("one two three", False)
    assert cut("", ("x",)) == ("", False)


def _stream(pieces: list[str], stops: tuple[str, ...]) -> tuple[str, bool]:
    cutter = StreamCutter(stops)
    out = "".join(cutter.feed(piece) for piece in pieces)
    if not cutter.found:
        out += cutter.flush()
    return out, cutter.found


def test_a_stop_sequence_split_over_chunks_is_found() -> None:
    assert _stream(["Thought: go\nObs", "ervation: made up"], ("\nObservation:",)) == (
        "Thought: go",
        True,
    )


def test_text_that_only_looks_like_a_stop_sequence_is_kept() -> None:
    assert _stream(["a\nObs", "tacle ahead"], ("\nObservation:",)) == ("a\nObstacle ahead", False)


def test_nothing_is_passed_on_after_the_cut() -> None:
    cutter = StreamCutter(("STOP",))
    assert cutter.feed("go STOP now") == "go "
    assert cutter.feed(" and more") == ""
    assert cutter.flush() == ""


def test_text_is_not_held_back_longer_than_needed() -> None:
    cutter = StreamCutter(("\n\nHuman:",))
    assert cutter.feed("Hello") == "Hello"
    assert cutter.feed(" there\n") == " there"
    assert cutter.feed("friend") == "\nfriend"


@pytest.mark.parametrize("seed", range(200))
def test_streaming_gives_the_same_text_as_cutting_the_whole_answer(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = "ab\n "
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
    stops = tuple(
        "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4)))
        for _ in range(rng.randint(1, 3))
    )
    pieces, at = [], 0
    while at < len(text):
        size = rng.randint(1, 5)
        pieces.append(text[at : at + size])
        at += size
    assert _stream(pieces, stops) == cut(text, stops)
