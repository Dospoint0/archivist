"""Plain helpers for the archivist.verify black-box tests.

Every failure message shows the input, the expected value and the actual value.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import pytest

from archivist.types import Citation, Claim, DraftAnswer, Location, Passage

FILE = "campaign/session3.md"


def show(inp: Any, expected: Any, actual: Any) -> str:
    return f"\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}"


def expect_eq(inp: Any, expected: Any, actual: Any) -> None:
    assert actual == expected, show(inp, expected, actual)


def expect_is(inp: Any, expected: Any, actual: Any) -> None:
    assert actual is expected, show(inp, expected, actual)


def expect_raises(fn: Callable[[], Any], inp: Any, excs: tuple[type[BaseException], ...]) -> None:
    names = " or ".join(e.__name__ for e in excs)
    try:
        result = fn()
    except excs:
        return
    except Exception as e:
        pytest.fail(show(inp, f"raises {names}", f"raised {type(e).__name__}: {e}"))
    pytest.fail(show(inp, f"raises {names}", f"no exception; returned {result!r}"))


# ------------------------------------------------------------------ builders

def loc(heading: str | None = None, page: int | None = None, timestamp: str | None = None) -> Location:
    return Location(heading=heading, page=page, timestamp=timestamp)


def passage(text: str, file: str = FILE, location: Location | None = None, score: float = 1.0) -> Passage:
    return Passage(file=file, location=location if location is not None else loc("Tavern"),
                   text=text, score=score)


def claim(quote: str, text: str | None = None, file: str = FILE,
          location: Location | None = None) -> Claim:
    return Claim(text=text if text is not None else f"Claim about: {quote}", quote=quote,
                 source=Citation(file=file, location=location if location is not None else loc("Tavern")))


def draft(summary: str, *claims: Claim) -> DraftAnswer:
    return DraftAnswer(summary=summary, claims=tuple(claims))


def brief_passages(ps: Sequence[Passage]) -> list[tuple]:
    """Compact description of passages for failure messages."""
    out = []
    for p in ps:
        text = p.text if len(p.text) <= 120 else p.text[:117] + "..."
        out.append((p.file, p.location.model_dump(exclude_none=True), text))
    return out


def brief_claims(cs: Sequence[Claim]) -> list[tuple]:
    return [(c.quote, c.source.file, c.source.location.model_dump(exclude_none=True)) for c in cs]


class Spy:
    """Records calls to support_check and returns a fixed or computed result."""

    def __init__(self, result: bool | Callable[[Claim, str], bool] = True):
        self.result = result
        self.calls: list[tuple[Claim, str]] = []

    def __call__(self, claim: Claim, joined: str) -> bool:
        self.calls.append((claim, joined))
        if callable(self.result):
            return self.result(claim, joined)
        return self.result
