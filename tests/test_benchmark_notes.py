"""Offline integrity and scoring checks for the personal notes control."""
from collections import Counter

from scripts.benchmark_notes import dataset, measure
from scripts.retrieval_variants import Span


def test_notes():
    """In frozen original cases. Expect unique questions, resolvable quotations and cross-note pairs."""
    docs, cases, gold = dataset()
    assert len(docs) == 24
    assert len(cases) == len(gold) == len({q["question"] for q in cases}) == 72
    assert Counter(q["kind"] for q in cases) == {"single": 36, "multi": 12, "unanswerable": 24}
    for case in cases:
        facts = gold[case["id"]]
        assert len(facts) == {"single": 1, "multi": 2, "unanswerable": 0}[case["kind"]]
        assert len(case["question"].splitlines()) == max(1, len(facts))
        assert len({refs[0].file for refs in facts}) == len(facts)
        for answer in case["answers"]:
            source, = answer["sources"]
            assert source["quote"] == answer["text"]
            assert docs[source["file"]].startswith(f"# {source['heading']}\n")


def test_measure():
    """In duplicate wording, missing parts and negatives. Expect citation, completeness and abstention gates."""
    docs = {"a": "the box", "b": "box"}
    a, b = Span("a", 0, 7), Span("b", 0, 3)
    assert not measure([("b", b)], [[a]], docs)["cited"]
    assert not measure([("a", a), ("b", None)], [[a], [b]], docs)["cited"]
    assert measure([("a", Span("a", 4, 7))], [[a]], docs) == dict(
        retrieved=True, anchored=False, cited=True)
    assert measure([("a", None)], [], docs)["declined"]
    assert not measure([("b", b)], [], docs)["declined"]
