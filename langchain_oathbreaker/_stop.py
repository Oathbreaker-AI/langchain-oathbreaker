"""Stop sequences, applied to the answer after it arrives.

Oathbreaker's API has no `stop` field, and a request that carries one is
refused. LangChain code still passes `stop` in places, so this package cuts the
answer at the first stop sequence itself. The model does not stop early: it
writes its whole answer and the account is charged for all of it.
"""

from __future__ import annotations

from collections.abc import Iterable


def stop_list(stop: str | Iterable[str] | None) -> tuple[str, ...]:
    """Return the stop sequences as a tuple, without empty ones."""
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,) if stop else ()
    return tuple(item for item in stop if isinstance(item, str) and item)


def cut(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    """Cut `text` before the first stop sequence in it.

    Returns:
        The text to keep, and whether a stop sequence was found.
    """
    first = -1
    for stop in stops:
        index = text.find(stop)
        if index != -1 and (first == -1 or index < first):
            first = index
    if first == -1:
        return text, False
    return text[:first], True


class StreamCutter:
    """Cut a stream of text at the first stop sequence.

    A stop sequence can arrive split over several chunks, so text that could be
    the start of one is held back until the next chunk settles it.
    """

    def __init__(self, stops: tuple[str, ...]) -> None:
        self._stops = stops
        self._held = ""
        self.found = False

    def feed(self, text: str) -> str:
        """Take the next piece of text and return what is safe to pass on."""
        if self.found:
            return ""
        kept, self.found = cut(self._held + text, self._stops)
        if self.found:
            self._held = ""
            return kept
        hold = 0
        for stop in self._stops:
            for size in range(min(len(stop) - 1, len(kept)), hold, -1):
                if kept.endswith(stop[:size]):
                    hold = size
                    break
        self._held = kept[len(kept) - hold :]
        return kept[: len(kept) - hold]

    def flush(self) -> str:
        """Return the text still held back. Call this when the answer has ended."""
        held, self._held = self._held, ""
        return held
