"""Regression tests for shared selection calls and separated answer evaluation.

Index: test_decode, test_evidence, test_stages_are_separate, test_summary, test_supplement,
test_citations, test_reader_consensus, test_binary_reader_veto, test_checked_gate.
"""
import pytest

from scripts import reader_replay as replay
from scripts import score_reader_replay as score
from scripts.retrieval_variants import Span


@pytest.mark.parametrize("text,ids", [
    ("0", []), ("[1]", [1]), ("1, 2", [1, 2]), ("[2,1]", [2, 1]),
    ("[2][1]", [2, 1]), ("[2], [1]", [2, 1]), ("[0]", None), ("9", None),
    ("1,1", None), ("0 [1]", None), ("1 because", None), ("", None),
])
def test_decode(text, ids):
    """In selection text. Accept only unambiguous references to supplied passages."""
    assert score.decode(dict(text=text, finish_reason="stop"), 8) == ids
    assert score.decode(dict(text=text, finish_reason="length"), 8) is None
    if ids and len(ids) > 1:
        assert score.decode(dict(text=text, finish_reason="stop"), 8, single=True) is None


def test_evidence():
    """In two premises and a distractor. Keep coverage, precision and decline validity separate."""
    rows = [dict(file=name, start=0, end=9) for name in "abc"]
    refs = [[Span(name, 2, 6)] for name in "ab"]
    assert score.evaluate([2, 1], rows, refs)["correct"]
    assert not score.evaluate([1], rows, refs)["correct"]
    mixed = score.evaluate([1, 2, 3], rows, refs)
    assert mixed["found"] == 2 and mixed["extra"] == 1 and not mixed["correct"]
    assert not score.evaluate(None, rows, [])["correct"]
    assert score.evaluate([], rows, [])["correct"]


def test_stages_are_separate():
    """In a common suggestion. Preserve the same visible evidence across selection and explanation."""
    item = dict(question="Which?", rows=[dict(text="Source")], hint="no answer")
    select = replay.scaled_prompt(item)
    answer = replay.scaled_prompt(item, True)
    assert "No explanation or answer" in select
    assert "calculate" not in select and "calculate" in answer
    assert select.split("<|im_start|>user")[1] == answer.split("<|im_start|>user")[1]


def test_summary():
    """In paired parts and a complex case. Count each case once and keep premises out of direct scores."""
    def line(key, kind, passed):
        """In synthetic gate outcome. Return one line with agreement between reader and selector."""
        result = dict(correct=passed, ids=[1] if passed else [], found=int(passed), required=1)
        return dict(trial=1, reader="tiny", key=key, kind=kind, passed=passed, seconds=1,
                    retrieved=True, reader_only=result, advised=result, gated=result)

    totals = score.summarize([line("a", "multi", True), line("a", "multi", False),
                              line("b", "inference", True)])
    direct = totals[1, "tiny", "direct"]
    assert direct["n"] == 1 and direct["blocked_available"] == 1 and direct["calls"] == 1
    assert direct["gated"] == 0 and totals[1, "tiny", "complex"]["covered"] == 1


def test_supplement():
    """In a cut-off premise. Only the control receives a new note, preserving every original ID."""
    docs = {"a": "actual evidence"}
    item = dict(rows=[dict(file="a", text="actual", start=0, end=6)])
    refs = [[Span("a", 7, 15)]]
    control = replay.supplement(item, refs, docs)
    assert control["supplemented"] and control["rows"][:-1] == item["rows"]
    assert control["rows"][-1]["text"] == docs["a"]
    assert replay.supplement(control, refs, docs) is None


@pytest.mark.parametrize("text,covered", [
    ("A result [1, 2].", True), ("A result [1] [2]", True),
    ("A result [1]", False), ("A result [1,9]", False), ("A result", False),
])
def test_citations(text, covered):
    """In generated prose. Check every referenced premise independently of result correctness."""
    rows = [dict(file=name, start=0, end=10) for name in "ab"]
    refs = [[Span(name, 0, 9)] for name in "ab"]
    assert score.citations(dict(text=text, finish_reason="stop"), rows, refs)["correct"] == covered


def test_reader_consensus():
    """In tied, vetoed and agreed suggestions. Require two matching positive IDs for majority."""
    from scripts.reader_votes import votes

    tied = dict(votes({"mini": 1, "tiny": 2, "deberta": 3}))
    assert tied["majority"] == tied["tiny+deberta"] == 0
    assert tied["tiny_gate_deberta"] == 3
    vetoed = dict(votes({"mini": 1, "tiny": 0, "deberta": 1}))
    assert vetoed["majority"] == 1 and vetoed["tiny_gate_deberta"] == 0
    agreed = dict(votes({"mini": 0, "tiny": 3, "deberta": 3}))
    assert agreed["tiny+deberta"] == agreed["majority"] == 3


def test_binary_reader_veto(monkeypatch):
    """In simultaneous valid and irrelevant proposals. Separate reader choice from decision acceptance."""
    from scripts import reader_votes

    choices = {m: dict(required=1, correct=n == 2, ids=[n])
               for m, n in zip(reader_votes.MODELS, (1, 1, 2), strict=True)}
    key = (100, "test", "Question?")
    monkeypatch.setattr(reader_votes, "proposals", lambda _: [(key, choices, "lookup", True)])
    decisions = {(*key, n): n == 2 for n in range(3)}
    counts = reader_votes.score(None, decisions)
    assert counts[100, "tiny+deberta"]["direct"] == 0
    assert counts[100, "deberta_pool"]["direct"] == 0
    assert counts[100, "agreement_or_decision"]["direct"] == 1


def test_checked_gate(tmp_path):
    """In mixed methods and sizes. Keep one qwen_all_check decision per scaled question or fail."""
    import json

    path = tmp_path / "final-traces.jsonl"
    row = dict(trial=100, key="a", question="?", split="validation", method="qwen_all_check",
               number=0, invalid=True)
    with path.open("w") as stream:
        for change in ({}, {"method": "qwen_narrow_first"}, {"split": "original"},
                       {"trial": 500, "number": 2, "invalid": False}):
            print(json.dumps(row | change), file=stream)
    assert score.checked_gate(tmp_path) == {(100, "a", "?"): (0, True), (500, "a", "?"): (2, False)}
    assert score.checked_gate(tmp_path, "qwen_narrow_first") == {(100, "a", "?"): (0, True)}
    with path.open("a") as stream:
        print(json.dumps(row), file=stream)
    with pytest.raises(ValueError, match="duplicate"):
        score.checked_gate(tmp_path)


def test_reviewed_labels_reject_changed_export():
    from scripts.report_complex import reviewed

    with pytest.raises(ValueError, match="review it"):
        list(reviewed(b"{}\n"))
