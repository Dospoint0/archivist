"""Shared helpers and fixtures for the black-box tests of `archivist.generated`.

The module under test is imported lazily inside a fixture so the test files
collect even before the module exists (each test then fails with a clear message).
Fixtures are imported into each test module explicitly (no conftest.py, to avoid
clashing with other hidden_tests folders).
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path

import pytest

WARNING_TEXT = (
    "<!-- App-owned file. You may correct it; your corrections are kept, "
    "but the app may rewrite other parts. -->"
)

T0 = datetime(2026, 12, 8, 11, 0, 0)  # naive -> taken as UTC
T0_STR = "2026-12-08T11:00:00Z"
T1 = datetime(2027, 1, 2, 3, 4, 5)
T1_STR = "2027-01-02T03:04:05Z"

OLD_MTIME_NS = 1_000_000_000 * 10**9  # 2001-09-09, clearly in the past


# --------------------------------------------------------------------------- #
# Reporting helpers: every failure prints input, expected and actual.
# --------------------------------------------------------------------------- #
def fail(what: str, inp, expected, actual) -> None:
    pytest.fail(
        f"{what}\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}",
        pytrace=False,
    )


def check(what: str, inp, expected, actual) -> None:
    if expected != actual:
        fail(what, inp, expected, actual)


def check_true(what: str, inp, condition: bool, expected_desc: str, actual) -> None:
    if not condition:
        fail(what, inp, expected_desc, actual)


def check_text(what: str, inp, expected: str, actual) -> None:
    if expected != actual:
        if isinstance(actual, str):
            diff = "\n".join(
                difflib.unified_diff(
                    expected.splitlines(keepends=True),
                    actual.splitlines(keepends=True),
                    "expected",
                    "actual",
                    lineterm="",
                )
            )
        else:
            diff = "(actual is not a str)"
        pytest.fail(
            f"{what}\n  input:    {inp!r}\n  expected: {expected!r}\n"
            f"  actual:   {actual!r}\n  diff:\n{diff}",
            pytrace=False,
        )


def expect_raises(exc_type, what: str, inp, fn):
    """Call fn(); it must raise exc_type. Returns the exception."""
    try:
        result = fn()
    except exc_type as exc:  # noqa: PERF203
        return exc
    except Exception as exc:  # wrong exception type
        fail(what, inp, f"raises {exc_type.__name__}", f"raised {type(exc).__name__}: {exc}")
    fail(what, inp, f"raises {exc_type.__name__}", f"returned {result!r}")
    return None  # unreachable


# --------------------------------------------------------------------------- #
# File helpers
# --------------------------------------------------------------------------- #
def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def snapshot(folder: Path) -> dict[str, bytes]:
    """All regular files under folder (hidden included) -> bytes."""
    out: dict[str, bytes] = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(folder).as_posix()] = p.read_bytes()
    return out


def files(folder: Path) -> list[str]:
    return sorted(snapshot(folder))


def write_user_file(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def generated_line(text: str) -> str | None:
    for line in text.split("\n"):
        if line.startswith("generated: "):
            return line[len("generated: "):]
    return None


def q(value: str) -> str:
    """JSON-style double-quoted form required by the contract."""
    return json.dumps(value, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def gen():
    try:
        return importlib.import_module("archivist.generated")
    except ImportError as exc:
        fail(
            "import the module under test",
            "import archivist.generated",
            "module importable",
            f"{type(exc).__name__}: {exc}",
        )


@pytest.fixture
def errs():
    return importlib.import_module("archivist.errors")


@pytest.fixture
def scan_mod():
    return importlib.import_module("archivist.scan")


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    root.mkdir()
    return root


@pytest.fixture
def manifest(vault, scan_mod):
    return scan_mod.Manifest.load(vault)
