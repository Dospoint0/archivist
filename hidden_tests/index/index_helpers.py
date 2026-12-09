"""Helpers for the archivist.index black-box tests.

Brief: SPEC.md, docs/contracts/common.md, types.md, index.md only.
Every failing assertion shows the input, the expected value and the actual value.

archivist.index is imported lazily (``ix()``) so these tests collect even when the
module does not exist yet; each test then fails with ModuleNotFoundError.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any, Iterator, Sequence

import pytest

# ---------------------------------------------------------------- reporting


def show(inp: Any, expected: Any, actual: Any) -> str:
    return f"\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}"


def expect_eq(inp: Any, expected: Any, actual: Any) -> None:
    assert actual == expected, show(inp, expected, actual)


def expect_true(inp: Any, expected_desc: str, cond: bool, actual: Any) -> None:
    assert cond, show(inp, expected_desc, actual)


# ---------------------------------------------------------------- module access


def ix():
    import archivist.index as m

    return m


def Location(**kw):
    from archivist.types import Location as L

    return L(**kw)


def doc(file: str, text: str, kind: str = "note", **kw):
    return ix().IndexDocument(file=file, kind=kind, text=text, **kw)


def chunk(d, profile):
    return ix().chunk_document(d, profile)


def compat_error_types() -> tuple[type[BaseException], ...]:
    """Typed index compatibility error: any exception class whose name contains
    'compat' exposed by archivist.index or archivist.errors (name not fixed by the
    contract)."""
    import archivist.errors as errors

    found: list[type[BaseException]] = []
    for mod in (ix(), errors):
        for name in dir(mod):
            obj = getattr(mod, name)
            if (
                isinstance(obj, type)
                and issubclass(obj, BaseException)
                and "compat" in name.lower()
                and obj not in found
            ):
                found.append(obj)
    return tuple(found)


# ---------------------------------------------------------------- fake profile

DIM = 512
STOPWORDS = {
    "a", "an", "the", "of", "at", "to", "in", "on", "and", "or", "is", "was",
    "who", "which", "what", "near", "md", "notes",
}
# Paraphrase groups: every word in a group maps to the same vector dimension.
SYNONYMS = {
    "physician": "doctor", "medic": "doctor", "doctor": "doctor",
    "healed": "treat", "treated": "treat", "cured": "treat",
    "injured": "wounded", "hurt": "wounded", "wounded": "wounded",
    "warrior": "soldier", "fighter": "soldier", "soldier": "soldier",
}


def _bucket(word: str) -> int:
    return int(hashlib.sha256(word.encode()).hexdigest(), 16) % (DIM - 1) + 1


def fake_vector(text: str) -> list[float]:
    """Hashed bag-of-words over lower-case words. Words containing an upper-case
    letter (invented proper names) and stopwords are invisible to the vector, so
    names can only be found by keyword search."""
    v = [0.0] * DIM
    v[0] = 0.1  # bias: never a zero vector
    for tok in re.findall(r"[A-Za-z]+", text):
        if any(c.isupper() for c in tok):
            continue
        w = tok.lower()
        if w in STOPWORDS:
            continue
        v[_bucket(SYNONYMS.get(w, w))] += 1.0
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


class FakeProfile:
    """Deterministic EmbeddingProfile: whitespace token counter, hashed vectors."""

    def __init__(
        self,
        profile_id: str = "fake-bow-v1",
        input_limit: int = 40,
        prefix_headroom: int = 12,
    ) -> None:
        self.profile_id = profile_id
        self.input_limit = input_limit
        self.prefix_headroom = prefix_headroom
        self.embed_calls: list[list[str]] = []

    @property
    def body_limit(self) -> int:
        return self.input_limit - self.prefix_headroom

    def count_tokens(self, prepared: str) -> int:
        return len(prepared.split())

    def embed(self, text: Sequence[str]) -> list[list[float]]:
        batch = [str(t) for t in text]
        self.embed_calls.append(batch)
        return [fake_vector(t) for t in batch]

    def embedded(self) -> list[str]:
        return [t for call in self.embed_calls for t in call]


@pytest.fixture
def profile() -> FakeProfile:
    return FakeProfile()


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "appdata" / "index"
    d.mkdir(parents=True)
    return d


@contextlib.contextmanager
def opened(data_dir: Path, profile) -> Iterator[Any]:
    idx = ix().open_index(data_dir, profile)
    try:
        yield idx
    finally:
        idx.close()


# ---------------------------------------------------------------- text helpers

WARNING = (
    "<!-- App-owned file. You may correct it; your corrections are kept, "
    "but the app may rewrite other parts. -->"
)


def companion_text(source: str, body: str) -> str:
    return (
        "---\n"
        "archivist: companion\n"
        f"source: {source}\n"
        f"source_hash: sha256:{'a' * 64}\n"
        "model: test-model 1.0\n"
        "generated: 2026-12-08T11:00:00Z\n"
        "---\n"
        f"{WARNING}\n"
        "\n"
        f"# {source}\n"
        "\n"
        f"{body}"
    )


def summary(chunks) -> list[tuple[Any, str]]:
    return [(c.location, c.text) for c in chunks]


def chunks_with(chunks, needle: str):
    return [c for c in chunks if needle in c.text]


def the_chunk_with(chunks, needle: str):
    found = chunks_with(chunks, needle)
    assert len(found) == 1, show(
        f"chunks containing {needle!r}", "exactly one chunk", summary(chunks)
    )
    return found[0]


def assert_verbatim_in_order(source: str, chunks) -> None:
    """Every chunk text is a contiguous substring of source; chunks appear in
    source order and do not overlap."""
    pos = 0
    for c in chunks:
        at = source.find(c.text, pos)
        assert c.text and at >= 0, show(
            source, f"chunk text found verbatim at/after offset {pos}", c.text
        )
        pos = at + len(c.text)


def snapshot(root: Path) -> dict[str, tuple[int, bytes] | None]:
    """Map of every path under root (relative) -> (size, sha) for files, None for dirs."""
    out: dict[str, tuple[int, bytes] | None] = {}
    if not root.exists():
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            out[os.path.relpath(os.path.join(dirpath, d), root)] = None
        for f in filenames:
            p = os.path.join(dirpath, f)
            if os.path.islink(p):
                out[os.path.relpath(p, root)] = (-1, os.readlink(p).encode())
                continue
            with open(p, "rb") as fh:
                data = fh.read()
            out[os.path.relpath(p, root)] = (len(data), hashlib.sha256(data).digest())
    return out
