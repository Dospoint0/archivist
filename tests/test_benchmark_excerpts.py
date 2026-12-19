"""Offline checks for passage selection, gating and original source fidelity."""
import sqlite3

import pytest

from scripts import score_excerpts as study
from scripts.retrieval_variants import Span


@pytest.mark.parametrize("margin,hard,confidence", [(-2, 0, 0), (-1, 0, 1), (0, 0, 1), (1, 1, 1)])
def test_routes(margin, hard, confidence):
    """In boundary margins. Verify skipped calls cost only reader time and advice uses its own output."""
    item = dict(margin=margin, seconds=1, number=2, rows=[{}, {}])
    plain = (dict(text=" 1\n", finish_reason="stop"), 2)
    advised = (dict(text="0", finish_reason="stop"), 3)
    args = item, plain, advised
    assert study.select("reader", *args) == (2 if hard else 0, 0, 1)
    assert study.select("hard", *args) == (hard, hard, 1 + hard * 2)
    assert study.select("confidence", *args) == (confidence, confidence, 1 + confidence * 2)
    assert study.select("qwen", *args) == (1, 1, 2)
    assert study.select("adjudicate", *args) == (0, 1, 4)
    assert study.select("hard_adjudicate", *args) == (0, hard, 1 + hard * 3)
    assert study.select("confidence_adjudicate", *args) == (0, confidence, 1 + confidence * 3)


@pytest.mark.parametrize("text,reason", [("0 [1]", "stop"), ("2", "stop"), ("0", "length"), ("", "stop")])
def test_invalid_is_not_abstention(text, reason):
    """In malformed or truncated generation. Reject even for absent facts."""
    call = (dict(text=text, finish_reason=reason), 1)
    item = dict(margin=1, seconds=1, rows=[{}])
    number, *_ = study.select("qwen", item, call, call)
    assert number is None
    assert study.score_line(number, item["rows"], []) == (None, False)
    assert study.score_line(0, item["rows"], []) == (None, True)


def test_original_excerpt():
    """In identical fragments from different files. Preserve full text and check source coordinates."""
    text = "  # café\nAnswer!\n"
    rows = [dict(file=name, start=0, end=len(text), text=text) for name in ("a", "b")]
    refs = [Span("b", 9, 15)]
    assert study.score_line(1, rows, refs) == (rows[0], False)
    row, correct = study.score_line(2, rows, refs)
    assert correct and row is rows[1] and row["text"] == text
    assert study.score_line(2, rows, [Span("b", 9, 99)]) == (row, False)


def test_missing_checkpoint(monkeypatch):
    """In missing paired calls. Fail before reporting any score."""
    monkeypatch.setattr(study, "inputs", lambda *_: [(1, "case", "question", [])])
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE outputs(id,digest,spans,response,seconds)")
        with pytest.raises(ValueError, match="Incomplete"):
            list(study.paired(db, None, {}))
    finally:
        db.close()


@pytest.mark.parametrize("text,expected", [("[1]", 1), ("[0]", None), ("[2]", None), ("[1] [1]", None)])
def test_bracket_diagnostic(text, expected):
    """In bracketed responses. Only opt-in single available excerpt IDs resolve."""
    call = (dict(text=text, finish_reason="stop"), 1)
    item = dict(margin=1, seconds=1, rows=[{}])
    assert study.select("qwen", item, call, call)[0] is None
    assert study.select("qwen", item, call, call, brackets=True)[0] == expected


def test_case_export(monkeypatch):
    """In two required sources. Verify order-specific pair scoring and literal indexed text in JSON."""
    import io
    import json

    rows = [dict(file=name, start=0, end=5, text=" abc\n") for name in ("a", "b")]
    facts = [[Span(name, 1, 4)] for name in ("a", "b")]
    cases = [dict(id="pair", kind="multi")]
    monkeypatch.setattr(study, "dataset", lambda: ({}, cases, {"pair": facts}))
    call = (dict(text="1", finish_reason="stop"), 1)
    pairs = iter((dict(key="pair", trial=t, margin=1, number=n, seconds=1, rows=rows, question=str(n)),
                  call, call) for t in (1, 2, 3) for n in (1, 2))
    monkeypatch.setattr(study, "paired", lambda *_: pairs)
    output = io.StringIO()
    totals = study.report(None, None, output)
    assert totals[1, "reader"]["multi"] == 1
    assert totals[1, "qwen"]["multi"] == 0
    assert totals[1, "qwen"]["facts"] == 1
    assert totals[1, "qwen"]["wrong_excerpt"] == 1
    record = json.loads(output.getvalue().splitlines()[0])
    assert [line["excerpt"] for line in record["lines"]] == rows
