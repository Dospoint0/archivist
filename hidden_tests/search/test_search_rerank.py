"""Search: single reranker call on raw texts, score validation, ordering, top_k, no threshold (P-96)."""

from __future__ import annotations

import math

import pytest

from search_helpers import FakeIndex, FakeRanker, expect_eq, expect_raises, make_hit, show, sr

Q = "Who gave the party the xyz quest?"


def _hits(texts: list[str]) -> list:
    return [make_hit(f"c{i:02d}", f"notes/n{i:02d}.md", text=t) for i, t in enumerate(texts)]


# ---------------------------------------------------------------- reranker call


def test_one_reranker_call_with_raw_chunk_texts_in_candidate_order():
    hybrid = [
        make_hit("c0", "a.md", text="  Grimble gave the quest.\n", prepared="a.md |  | sum\n  Grimble gave the quest.\n"),
        make_hit("c1", "b.md", text="The tavern was loud.", prepared="b.md | | sum\nThe tavern was loud."),
    ]
    pool = [make_hit("x0", "linked.md", text="Linked passage – ünïcode ✓", prepared="linked.md | | s\nLinked passage – ünïcode ✓")]
    index = FakeIndex(hybrid, links={"a.md": ("linked.md",)}, pool=pool)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    inp = {"question": Q, "candidates": [(h.chunk.id, h.chunk.text, h.chunk.prepared) for h in hybrid + pool]}
    expect_eq({**inp, "check": "reranker call count"}, 1, len(ranker.calls))
    question, texts = ranker.calls[0]
    expect_eq({**inp, "check": "question given to reranker"}, Q, question.strip())
    expect_eq({**inp, "check": "texts given to reranker (raw, not prepared)"}, [h.chunk.text for h in hybrid + pool], texts)


def test_reranker_called_once_for_many_candidates():
    hybrid = _hits([f"text {i}" for i in range(20)])
    pool = [make_hit(f"x{i}", "linked.md", text=f"linked {i}") for i in range(10)]
    index = FakeIndex(hybrid, links={"notes/n00.md": ("linked.md",)}, pool=pool)
    ranker = FakeRanker()
    sr().search(Q, index, ranker)
    expect_eq({"candidates": 30, "check": "reranker call count"}, 1, len(ranker.calls))
    expect_eq({"candidates": 30, "check": "texts per call"}, 30, len(ranker.calls[0][1]))


# ---------------------------------------------------------------- score validation


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("position", [0, 2])
def test_non_finite_scores_rejected(bad, position):
    hybrid = _hits(["a", "b", "c"])
    scores = [1.0, 2.0, 3.0]
    scores[position] = bad

    ranker = FakeRanker(fn=lambda q, t: list(scores))
    expect_raises(
        {"candidates": 3, "scores": scores},
        Exception,
        lambda: sr().search(Q, FakeIndex(hybrid), ranker),
    )


@pytest.mark.parametrize("bad", ["0.5", None, [1.0], object()])
def test_non_numeric_scores_rejected(bad):
    hybrid = _hits(["a", "b"])
    ranker = FakeRanker(fn=lambda q, t: [1.0, bad])
    expect_raises(
        {"candidates": 2, "scores": [1.0, bad]},
        Exception,
        lambda: sr().search(Q, FakeIndex(hybrid), ranker),
    )


@pytest.mark.parametrize("returned", [[], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0] * 10])
def test_wrong_score_count_rejected(returned):
    hybrid = _hits(["a", "b", "c"])
    ranker = FakeRanker(fn=lambda q, t: list(returned))
    expect_raises(
        {"candidates": 3, "scores": returned},
        Exception,
        lambda: sr().search(Q, FakeIndex(hybrid), ranker),
    )


def test_wrong_count_rejected_even_when_top_k_smaller():
    # 3 candidates, 2 scores, top_k=1: truncation must not hide the mismatch.
    hybrid = _hits(["a", "b", "c"])
    ranker = FakeRanker(fn=lambda q, t: [5.0, 4.0])
    expect_raises(
        {"candidates": 3, "scores": [5.0, 4.0], "top_k": 1},
        Exception,
        lambda: sr().search(Q, FakeIndex(hybrid), ranker, top_k=1),
    )


def test_reranker_failure_is_not_replaced_by_fabricated_scores():
    hybrid = _hits(["a", "b"])

    def boom(q, t):
        raise RuntimeError("reranker runtime failed")

    expect_raises(
        {"candidates": 2, "ranker": "raises RuntimeError"},
        Exception,
        lambda: sr().search(Q, FakeIndex(hybrid), FakeRanker(fn=boom)),
    )


def test_scores_returned_as_tuple_accepted():
    hybrid = _hits(["a", "b"])
    ranker = FakeRanker(fn=lambda q, t: (0.25, 0.75))
    result = sr().search(Q, FakeIndex(hybrid), ranker)
    expect_eq({"scores": (0.25, 0.75)}, ["b", "a"], [p.text for p in result.passages])


# ---------------------------------------------------------------- ordering


def test_sorted_by_reranker_score_not_hybrid_score():
    hybrid = [
        make_hit("c0", "a.md", text="first", score=0.99),
        make_hit("c1", "b.md", text="second", score=0.50),
        make_hit("c2", "c.md", text="third", score=0.10),
    ]
    ranker = FakeRanker({"first": -1.0, "second": 0.5, "third": 7.0})
    result = sr().search(Q, FakeIndex(hybrid), ranker)
    inp = {"hybrid scores": [0.99, 0.50, 0.10], "reranker": ranker.by_text}
    expect_eq(inp, ["third", "second", "first"], [p.text for p in result.passages])
    expect_eq({**inp, "check": "scores"}, [7.0, 0.5, -1.0], [p.score for p in result.passages])


def test_ties_keep_candidate_order():
    texts = ["t0", "t1", "t2", "t3", "t4"]
    hybrid = _hits(texts)
    ranker = FakeRanker({"t0": 1.0, "t1": 2.0, "t2": 1.0, "t3": 2.0, "t4": 1.0})
    result = sr().search(Q, FakeIndex(hybrid), ranker)
    inp = {"candidate order": texts, "scores": ranker.by_text}
    expect_eq(inp, ["t1", "t3", "t0", "t2", "t4"], [p.text for p in result.passages])


def test_ties_between_hybrid_and_expansion_keep_hybrid_first():
    hybrid = [make_hit("h0", "seed.md", text="hyb0"), make_hit("h1", "seed.md", text="hyb1")]
    pool = [make_hit("e0", "linked.md", text="exp0"), make_hit("e1", "linked.md", text="exp1")]
    index = FakeIndex(hybrid, links={"seed.md": ("linked.md",)}, pool=pool)
    ranker = FakeRanker({"hyb0": 0.0, "hyb1": 3.0, "exp0": 3.0, "exp1": 0.0})
    result = sr().search(Q, index, ranker)
    inp = {"candidate order": ["hyb0", "hyb1", "exp0", "exp1"], "scores": ranker.by_text}
    expect_eq(inp, ["hyb1", "exp0", "hyb0", "exp1"], [p.text for p in result.passages])


@pytest.mark.parametrize("top_k", [1, 2, 3, 5])
def test_top_k_takes_best_after_sorting(top_k):
    texts = [f"t{i}" for i in range(6)]
    scores = {"t0": 0.1, "t1": 0.9, "t2": 0.5, "t3": 0.7, "t4": 0.3, "t5": 0.8}
    result = sr().search(Q, FakeIndex(_hits(texts)), FakeRanker(scores), top_k=top_k)
    expected = ["t1", "t5", "t3", "t2", "t4", "t0"][:top_k]
    expect_eq({"scores": scores, "top_k": top_k}, expected, [p.text for p in result.passages])


def test_default_top_k_is_8():
    texts = [f"t{i:02d}" for i in range(12)]
    scores = {t: float(i) for i, t in enumerate(texts)}
    result = sr().search(Q, FakeIndex(_hits(texts)), FakeRanker(scores))
    expect_eq({"candidates": 12, "top_k": "default"}, texts[::-1][:8], [p.text for p in result.passages])


def test_fewer_candidates_than_top_k_returns_all():
    texts = ["a", "b", "c"]
    result = sr().search(Q, FakeIndex(_hits(texts)), FakeRanker({"a": 1.0, "b": 3.0, "c": 2.0}), top_k=8)
    expect_eq({"candidates": 3, "top_k": 8}, ["b", "c", "a"], [p.text for p in result.passages])


# ---------------------------------------------------------------- no threshold


def test_no_score_threshold_low_and_negative_scores_still_returned():
    texts = ["a", "b", "c"]
    scores = {"a": -1e6, "b": -0.0001, "c": 0.0}
    result = sr().search(Q, FakeIndex(_hits(texts)), FakeRanker(scores))
    inp = {"scores": scores}
    expect_eq(inp, ["c", "b", "a"], [p.text for p in result.passages])
    expect_eq({**inp, "check": "scores"}, [0.0, -0.0001, -1e6], [p.score for p in result.passages])


def test_all_zero_scores_still_returned():
    texts = ["a", "b"]
    result = sr().search(Q, FakeIndex(_hits(texts)), FakeRanker())
    expect_eq({"scores": [0.0, 0.0]}, ["a", "b"], [p.text for p in result.passages])
