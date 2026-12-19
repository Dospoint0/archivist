"""Check conditional calls, alternative proposals, disagreement, vetoes and pair scoring."""
import pytest

from scripts.intern_decision import render
from scripts.review_candidates import candidates
from scripts.score_review import routes, summarize


def replay(tiny=1, primary=2, shortlist=(2,), support=(2,), alternate=(1,)):
    """In synthetic proposals. Out every reviewed ID and its path with the same available candidates."""
    readers = dict(mini=3, tiny=tiny, deberta=primary)
    advised = dict(tiny=shortlist, deberta=alternate)
    checks = {m: {i: i in support for i in candidates(readers, advised)} for m in ["qwen", "jev"]}
    return {name: (n, calls) for name, n, calls in routes(readers, advised, checks)}


def test_disagreement():
    """In a split vote. Verify ordering and avoid retesting an unchanged passage."""
    result = replay(shortlist=(2, 1), support=(1,))
    assert result["jev_replace"] == (1, [("jev", 2), ("qwen", 0), ("jev", 1)])
    assert result["jev_retry"] == (1, [("jev", 2), ("jev", 1)])
    assert result["qwen_all_check"] == (0, [("qwen", 0), ("qwen", 2)])
    assert result["qwen_narrow_first"] == (1, [("qwen", 2), ("qwen", 1), ("qwen", 0)])
    assert result["repeat"] == (0, [("qwen", 0), ("qwen", -1)])
    for _, calls in result.values():
        assert len(calls) == len(set(calls))


def test_agreement():
    """In a shared wrong proposal. Distinguish automatic acceptance and independent veto."""
    result = replay(tiny=2, support=())
    assert result["wide_vote"] == (2, [])
    assert result["qwen_all_check"] == (0, [("qwen", 2)])
    assert result["jev_tie"] == (2, [])


def test_abstention():
    """In one or two declines. Only explicit rescue routes may revive a surviving nomination."""
    result = replay(tiny=0)
    assert result["wide_vote"] == result["qwen_all_check"] == (0, [])
    assert result["jev_checked_rescue"] == (2, [("qwen", 0), ("jev", 2)])
    assert all(n == 0 and not calls for n, calls in replay(tiny=0, primary=0).values())


def test_accounting():
    """In a failed pair and a complex case. Count one failure and separate gate admissions and transitions."""
    row = dict(trial=1, method="test", category="direct", key="pair", ok=True, calls=[("qwen", 0)])
    rows = [row, dict(row, ok=False, calls=[("jev", 2), ("qwen", 0)]),
            dict(row, key="multi", category="supported")]
    result = summarize(rows)[1, "test"]
    assert result["direct"] == 0 and result["supported"] == 1
    assert result["calls"] == 3 and result["switches"] == 2 and result["dual"] == 1


def test_reserved_marker():
    """In a marker collision. Reject before tokenization to preserve the decision position."""
    with pytest.raises(ValueError, match="Reserved"):
        render("system", None, "notes <decision>", "question")


def test_only_one_reviewer_available():
    """In a standalone decision replay. Skip cross-model branches that lack Qwen binary scores."""
    ids = dict(mini=1, tiny=1, deberta=2)
    proposed = dict(tiny=[2], deberta=[1])
    scored = {m: n for m, n, _ in routes(ids, proposed, {"intern": {1: True, 2: False}})}
    assert scored["intern_tie"] == 0 and scored["intern_retry"] == 1
    assert "intern_challenge" not in scored


def test_confirmation_does_not_add_unproposed_evidence():
    """In a wide review that adds a distractor. Require reader endorsement before final binary scoring."""
    result = replay(shortlist=(4,), support=(4,))
    assert result["qwen_all_check"] == (0, [("qwen", 0)])
    assert result["qwen_wide_first"] == (4, [("qwen", 0), ("qwen", 4)])


def test_unique_positive_candidate():
    """In a sole positive second candidate. Verify cheaper routes avoid wider inference."""
    result = replay(support=(1,))
    assert result["jev_screen"] == (0, [("jev", 2)])
    assert result["jev_screen_retry"] == result["jev_break_tie"] == (1, [("jev", 2), ("jev", 1)])
    assert result["jev_narrow_first"][1][-1] == ("qwen", 0)
