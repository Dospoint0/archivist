"""Search: blank questions, hybrid limit, top_k validation, empty hybrid (P-95)."""

from __future__ import annotations

import pytest

from search_helpers import (
    ExplodingIndex,
    ExplodingRanker,
    FakeIndex,
    FakeRanker,
    expect_eq,
    expect_raises,
    make_hit,
    show,
    sr,
)


def _hits(n: int, prefix: str = "h") -> list:
    return [make_hit(f"{prefix}{i:03d}", f"notes/{prefix}{i:03d}.md") for i in range(n)]


# ---------------------------------------------------------------- blank question


@pytest.mark.parametrize("question", ["", " ", "   ", "\t", "\n", " \t\r\n  "])
def test_blank_question_returns_empty_without_calls(question):
    index, ranker = ExplodingIndex(), ExplodingRanker()
    result = sr().search(question, index, ranker)
    inp = {"question": question}
    expect_eq(inp, (), result.passages)
    expect_eq(inp, None, result.closest_note)
    expect_eq({**inp, "check": "index calls"}, [], index.calls)
    expect_eq({**inp, "check": "ranker calls"}, [], ranker.calls)


def test_blank_question_returns_search_result_type():
    result = sr().search("   ", ExplodingIndex(), ExplodingRanker())
    assert isinstance(result, sr().SearchResult), show("   ", "SearchResult", type(result))


# ---------------------------------------------------------------- hybrid limit


@pytest.mark.parametrize(
    "top_k, expected_limit",
    [(None, 20), (1, 20), (5, 20), (8, 20), (19, 20), (20, 20), (21, 21), (25, 25), (50, 50)],
)
def test_hybrid_limit_is_20_or_top_k_if_larger(top_k, expected_limit):
    index = FakeIndex(_hits(60))
    ranker = FakeRanker()
    kwargs = {} if top_k is None else {"top_k": top_k}
    sr().search("who gave the quest?", index, ranker, **kwargs)
    calls = index.calls_named("hybrid")
    inp = {"top_k": top_k or "default (8)"}
    expect_eq({**inp, "check": "number of hybrid calls"}, 1, len(calls))
    limit = calls[0]["limit"]
    expect_eq({**inp, "check": "hybrid limit"}, expected_limit, limit)
    assert type(limit) is int, show(inp, "limit of type int", type(limit))


def test_hybrid_receives_the_question():
    q = "What was the name of the NPC that gave the party the xyz quest?"
    index = FakeIndex(_hits(3))
    sr().search(q, index, FakeRanker())
    calls = index.calls_named("hybrid")
    expect_eq({"question": q, "check": "hybrid calls"}, 1, len(calls))
    expect_eq({"question": q, "check": "question passed to hybrid"}, q, calls[0]["question"].strip())


def test_hybrid_candidates_beyond_20_used_when_top_k_larger():
    hits = _hits(30)
    index = FakeIndex(hits)
    ranker = FakeRanker()
    result = sr().search("q", index, ranker, top_k=25)
    expected_texts = [h.chunk.text for h in hits[:25]]
    expect_eq({"top_k": 25, "hybrid size": 30, "check": "ranker texts"}, expected_texts, ranker.calls[0][1])
    expect_eq({"top_k": 25, "check": "passage count"}, 25, len(result.passages))


# ---------------------------------------------------------------- top_k validation


@pytest.mark.parametrize("bad", [0, -1, -8, True, False, 1.5, 8.0, "8", None])
def test_invalid_top_k_rejected(bad):
    index = FakeIndex(_hits(3))
    expect_raises(
        {"question": "who?", "top_k": bad},
        (ValueError, TypeError),
        lambda: sr().search("who?", index, FakeRanker(), top_k=bad),
    )


@pytest.mark.parametrize("good", [1, 2, 8, 100])
def test_valid_top_k_accepted(good):
    hits = _hits(3)
    result = sr().search("who?", FakeIndex(hits), FakeRanker(), top_k=good)
    expect_eq({"top_k": good, "candidates": 3}, min(good, 3), len(result.passages))


# ---------------------------------------------------------------- empty hybrid


def test_empty_hybrid_returns_empty_without_reranker():
    index = FakeIndex(())
    ranker = ExplodingRanker()
    result = sr().search("nothing matches this", index, ranker)
    inp = {"hybrid": ()}
    expect_eq(inp, (), result.passages)
    expect_eq(inp, None, result.closest_note)
    expect_eq({**inp, "check": "ranker calls"}, [], ranker.calls)


def test_empty_hybrid_never_expands_into_graph_chunks():
    # Nothing seeds the expansion, so even an index that would return chunks yields nothing.
    stray = make_hit("stray0", "stray.md")
    index = FakeIndex((), links={"stray.md": ("other.md",)}, fixed_chunks=(stray,))
    ranker = ExplodingRanker()
    result = sr().search("nothing", index, ranker)
    expect_eq({"hybrid": (), "chunks_for would give": ["stray0"]}, (), result.passages)
    expect_eq({"check": "ranker calls"}, [], ranker.calls)
