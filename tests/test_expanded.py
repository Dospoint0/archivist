"""Offline coverage and generation scoring without downloaded material or CUDA."""
from scripts.benchmark_expanded import candidates, coverage, retrieve, select
from scripts.benchmark_expanded_answers import prompt
from scripts.retrieval_variants import Span
from scripts.score_expanded import score

DOCS = {"article": "The eagle.\n\nA fox.\n\n"}
ROWS = [Span("article", 0, 10), Span("article", 10, 18)]
CASE = dict(file="article", f=[[[4, 9]], [[14, 17]]])


def test_ordered_compound():
    """In two independent parts. Check rank interleaving and reference coverage."""
    class Ranker:
        def rank(self, question, items, docs):
            """In one query part. Return the matching paragraph first."""
            return sorted(items, key=lambda s: question not in docs[s.file][s.start:s.end]), 0

    assert candidates("article", DOCS["article"]) == ROWS
    ranked = retrieve("fox\neagle", "article", DOCS, Ranker())
    assert ranked == ROWS[::-1]
    assert coverage(CASE, ranked[:1]) == [False, True]
    assert coverage(CASE, select(ranked, DOCS)) == [True, True]
    assert "fox" not in prompt("Bird?", ROWS[:1], DOCS)


def test_utf8_budget_and_alternatives():
    """In overlapping references and multibyte input. Check precise bytes and same-source matching."""
    docs = {"a": "éa"}
    assert select([Span("a", 0, 1)], docs, budget=2) == [Span("a", 0, 1)]
    assert coverage(dict(file="a", f=[[[0, 1], [1, 2]]]), [Span("a", 1, 2)]) == [True]
    assert coverage(CASE, [Span("other", 0, 18)]) == [False, False]


def test_citations_and_partial_credit():
    """In exact, reordered and repeated answers. Separate citation location from phrase accuracy."""
    good = score(CASE, ROWS, DOCS, "the eagle\n[1]\nFox [2]")
    assert good["exact"] and good["cited"] and good["f1"] == 1
    wrong = score(CASE, ROWS, DOCS, "eagle [2]\nfox [3]")
    assert wrong["exact"] and not wrong["cited"]
    assert score(CASE, ROWS, DOCS, "eagle [1]")["f1"] == 0.5
    assert not score(CASE, ROWS, DOCS, "eagle [1]\nfox [2]\nfox [2]")["exact"]


def test_abstention():
    """In negatives. Require an explicit standalone abstention."""
    assert score({"f": []}, ROWS, DOCS, "UNKNOWN")["exact"]
    assert not score({"f": []}, ROWS, DOCS, "")["exact"]
    assert not score({"f": []}, ROWS, DOCS, "UNKNOWN [1]")["exact"]


def test_inclusion_is_not_exactness():
    """In a verbose or repeated answer. Credit token inclusion only across whole words."""
    verbose = score(CASE, ROWS, DOCS, "The eagle flew away [1]\nred fox [2]")
    assert verbose["includes"] and not verbose["exact"]
    assert not score(CASE, ROWS, DOCS, "eagle [1]\nfoxhound [2]")["includes"]
    assert not score(CASE, ROWS, DOCS, "[1]\n[2]")["cited"]


def test_checkpoint_review():
    """In a single stored trial. Verify prompt identity checks and compact coverage reporting."""
    import hashlib
    import json
    import sqlite3
    from contextlib import closing

    import pytest

    from scripts.score_expanded import review

    case = dict(CASE, q="Which animals?", split="dev")
    digest = hashlib.sha256(prompt(case["q"], ROWS[:1], DOCS).encode()).hexdigest()
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE outputs(id, digest, spans, response, usage, seconds, peak)")
        db.execute("INSERT INTO outputs VALUES(0, ?, ?, ?, '{}', 1, 100)",
                   (digest, json.dumps(ROWS[:1]), json.dumps({"text": "eagle [1]"})))
        with pytest.raises(ValueError, match="Evidence"):
            list(review(db, DOCS, [case]))
        item, = review(db, DOCS, [case], compact=True)
        assert not item["covered"] and not item["exact"]
        db.execute("UPDATE outputs SET digest='changed'")
        with pytest.raises(ValueError, match="prompt mismatch"):
            list(review(db, DOCS, [case], compact=True))
