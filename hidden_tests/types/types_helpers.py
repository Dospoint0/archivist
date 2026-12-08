"""Plain helpers for the archivist.types black-box tests.

Every failure message shows the input, the expected value and the actual value.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest


def show(inp: Any, expected: Any, actual: Any) -> str:
    return f"\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}"


def expect_eq(inp: Any, expected: Any, actual: Any) -> None:
    assert actual == expected, show(inp, expected, actual)


def expect_true(inp: Any, expected_desc: str, cond: bool, actual: Any) -> None:
    assert cond, show(inp, expected_desc, actual)


def expect_raises(fn: Callable[[], Any], inp: Any, excs: tuple[type[BaseException], ...]) -> None:
    """Call fn(); fail with input/expected/actual unless it raises one of excs."""
    names = " or ".join(e.__name__ for e in excs)
    try:
        result = fn()
    except excs:
        return
    except Exception as e:  # wrong exception type
        pytest.fail(show(inp, f"raises {names}", f"raised {type(e).__name__}: {e}"))
    pytest.fail(show(inp, f"raises {names}", f"no exception; returned {result!r}"))


def expect_ok(fn: Callable[[], Any], inp: Any) -> Any:
    """Call fn(); fail with input/expected/actual if it raises."""
    try:
        return fn()
    except Exception as e:
        pytest.fail(show(inp, "constructs without error", f"raised {type(e).__name__}: {e}"))
