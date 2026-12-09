"""Helpers for the archivist.search black-box tests.

Brief: SPEC.md, docs/contracts/types.md, index.md and search.md only.
Every failing assertion shows the input, the expected value and the actual value.

archivist.search is imported lazily (``sr()``) so these tests collect even when the
module does not exist yet; each test then fails with ModuleNotFoundError.
The typed objects come from archivist.types and archivist.index (public types).
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Iterable, Sequence

from archivist.index import IndexDocument, IndexedChunk, IndexHit
from archivist.types import Location, Passage

__all__ = [
    "ExplodingIndex",
    "ExplodingRanker",
    "FakeIndex",
    "FakeRanker",
    "IndexDocument",
    "IndexedChunk",
    "IndexHit",
    "Location",
    "Passage",
    "chunk_ids",
    "expect_eq",
    "expect_raises",
    "make_hit",
    "show",
    "sr",
]

# ---------------------------------------------------------------- reporting


def show(inp: Any, expected: Any, actual: Any) -> str:
    return f"\n  input:    {inp!r}\n  expected: {expected!r}\n  actual:   {actual!r}"


def expect_eq(inp: Any, expected: Any, actual: Any) -> None:
    assert actual == expected, show(inp, expected, actual)


def expect_raises(inp: Any, excs: Any, fn: Callable[[], Any]) -> BaseException:
    """Call fn and require one of `excs`; report input/expected/actual otherwise."""
    try:
        actual = fn()
    except (ImportError, AttributeError, NameError) as exc:
        # A missing module or function is never the expected rejection.
        raise AssertionError(show(inp, f"raise {excs!r}", f"raised {type(exc).__name__}: {exc}")) from exc
    except excs as exc:  # noqa: B902
        return exc
    except Exception as exc:  # wrong exception type
        raise AssertionError(show(inp, f"raise {excs!r}", f"raised {type(exc).__name__}: {exc}")) from exc
    raise AssertionError(show(inp, f"raise {excs!r}", f"returned {actual!r}"))


def sr():
    """The module under test, imported lazily."""
    return importlib.import_module("archivist.search")


# ---------------------------------------------------------------- builders


def make_hit(
    cid: str,
    file: str,
    *,
    text: str | None = None,
    score: float = 0.0,
    kind: str = "note",
    source_file: str | None = None,
    location: Location | None = None,
    prepared: str | None = None,
) -> IndexHit:
    """One IndexHit. `prepared` differs from the raw `text` on purpose."""
    raw = text if text is not None else f"raw text of {cid}"
    loc = location if location is not None else Location()
    chunk = IndexedChunk(
        id=cid,
        file=file,
        location=loc,
        text=raw,
        prepared=prepared if prepared is not None else f"{file} | PREFIX | summary\n{raw}",
    )
    doc = IndexDocument(file=file, kind=kind, text=f"document text of {file}", source_file=source_file)
    return IndexHit(chunk=chunk, score=float(score), document=doc)


def chunk_ids(hits: Iterable[IndexHit]) -> list[str]:
    return [h.chunk.id for h in hits]


# ---------------------------------------------------------------- fakes


class FakeIndex:
    """Deterministic SearchIndex fake that records every call.

    hybrid_hits: returned by hybrid(), truncated to `limit` (as a real index would).
    links: adjacency (file -> linked files); neighbors() returns the sorted,
        deduplicated union for the given files, like VaultIndex.neighbors.
    pool: candidate chunks for chunks_for(); returned filtered to the requested
        files, in pool order (the pool is the "retrieval order").
    fixed_chunks: when set, chunks_for() returns exactly this tuple whatever the files.
    """

    def __init__(
        self,
        hybrid_hits: Sequence[IndexHit] = (),
        *,
        links: dict[str, Sequence[str]] | None = None,
        pool: Sequence[IndexHit] = (),
        fixed_chunks: Sequence[IndexHit] | None = None,
    ) -> None:
        self.hybrid_hits = tuple(hybrid_hits)
        self.links = {k: tuple(v) for k, v in (links or {}).items()}
        self.pool = tuple(pool)
        self.fixed_chunks = None if fixed_chunks is None else tuple(fixed_chunks)
        self.calls: list[tuple[str, Any]] = []

    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]:
        self.calls.append(("hybrid", {"question": question, "limit": limit}))
        return self.hybrid_hits[:limit]

    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]:
        files = list(files)
        self.calls.append(("neighbors", files))
        out: set[str] = set()
        for f in files:
            out.update(self.links.get(f, ()))
        return tuple(sorted(out))

    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]:
        files = list(files)
        self.calls.append(("chunks_for", files))
        if self.fixed_chunks is not None:
            return self.fixed_chunks
        wanted = set(files)
        return tuple(h for h in self.pool if h.chunk.file in wanted)

    def calls_named(self, name: str) -> list[Any]:
        return [args for n, args in self.calls if n == name]


class FakeRanker:
    """Deterministic Ranker fake that records every call.

    by_text: score for each raw text (missing texts score 0.0), or
    fn: custom function (question, texts) -> scores.
    """

    def __init__(
        self,
        by_text: dict[str, Any] | None = None,
        *,
        fn: Callable[[str, list[str]], Sequence[Any]] | None = None,
    ) -> None:
        self.by_text = dict(by_text or {})
        self.fn = fn
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, question: str, texts: Sequence[str]) -> Sequence[float]:
        texts = list(texts)
        self.calls.append((question, texts))
        if self.fn is not None:
            return self.fn(question, texts)
        return [float(self.by_text.get(t, 0.0)) for t in texts]


class ExplodingIndex:
    """SearchIndex whose every method fails the test (blank-question checks)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def hybrid(self, question, *, limit):  # pragma: no cover - must not be called
        self.calls.append("hybrid")
        raise AssertionError(f"hybrid called: question={question!r} limit={limit!r}")

    def neighbors(self, files):  # pragma: no cover
        self.calls.append("neighbors")
        raise AssertionError(f"neighbors called: files={files!r}")

    def chunks_for(self, files):  # pragma: no cover
        self.calls.append("chunks_for")
        raise AssertionError(f"chunks_for called: files={files!r}")


class ExplodingRanker:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def score(self, question, texts):  # pragma: no cover - must not be called
        self.calls.append("score")
        raise AssertionError(f"score called: question={question!r} texts={texts!r}")
