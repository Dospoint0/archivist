"""Offline tests for the scaled notes fixture without local research downloads."""
import hashlib
import json
from collections import Counter

import pytest

from scripts import prepare_note_vaults as study


def test_nested_vaults(monkeypatch, tmp_path):
    """In synthetic paragraphs. Check deterministic nested snapshots, provenance and isolated labels."""
    source = "\n\n".join(f"Paragraph {n}" for n in range(1200))
    monkeypatch.setattr(study, "dataset", lambda: ({"article": source}, []))
    docs, cases = study.build()
    assert (docs, cases) == study.build()
    assert len({case["question"] for case in cases}) == 200
    assert Counter(case["split"] for case in cases) == {"dev": 160, "validation": 40}
    assert sum(case["kind"] == "missing" for case in cases) == 60
    assert all((case["target"] is None) == (not case["answers"]) for case in cases)
    gold = study.answer_key(cases, dict(list(docs.items())[:100]))
    for case in cases:
        if case["kind"] in {"synthesis", "calculation", "inference"}:
            assert len({refs[0].file for refs in gold[case["id"]]}) >= 2

    root = tmp_path / "study"
    study.save(root, docs, cases)
    with pytest.raises(FileExistsError):
        study.save(root, docs, cases)
    assert [json.loads(line) for line in (root / "questions.jsonl").read_bytes().splitlines()] == cases
    previous = {}
    for size in study.SIZES:
        folder = root / str(size)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        assert previous.items() <= manifest.items()
        assert len(manifest) == size
        assert all(name.endswith(".md") for name in manifest)
        assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (folder / "vault").iterdir()} == manifest
        previous = manifest


def test_reasoning_targets():
    """In generated events. Independently derive numeric and conditional targets from premise strings."""
    rng = study.random.Random(101)
    for index in range(20):
        _, data = study.project(index, rng)
        rows = {q["kind"]: q for q in study.questions(index, data)}
        calc = rows["calculation"]
        opening, delivery = [a["text"] for a in calc["answers"]]
        total = int(opening.split()[-1]) + int(delivery.split()[1])
        assert calc["target"] == total
        inference = rows["inference"]
        gap = total - int(inference["answers"][0]["text"].split()[2])
        assert inference["target"] == (f"Yes, {gap} spare" if gap > 0 else f"No, short by {-gap}")
        projection = rows["projection"]
        sessions = int(projection["question"].split()[-2])
        assert projection["target"] == sessions * int(projection["answers"][0]["text"].split()[2])
