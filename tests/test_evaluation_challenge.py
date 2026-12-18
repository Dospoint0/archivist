"""Offline integrity checks for the separate Babbage evidence challenge."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "fixtures" / "evaluation-challenge"


def test_babbage_snapshot():
    """In: chapter bytes. Out: assert canonical paths and digest to detect source drift."""
    vault = ROOT / "vault"
    paths = sorted(vault.glob("*/*.md"))
    assert paths == [vault / "babbage" / f"chapter-{i:02d}.md" for i in range(1, 36)]
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(vault).as_posix()}\n"
        for p in paths
    )
    assert hashlib.sha256(manifest.encode()).hexdigest() == (
        "d7c353618b6539c1f723e29e865b3aca1dc81e10ae46ec1edf7c9b8a8bc30638"
    )


def test_babbage_labels():
    """In: question rows. Out: assert unique questions, source scope and verbatim evidence."""
    rows = [json.loads(s) for s in (ROOT / "questions.jsonl").read_text("utf-8").splitlines()]
    assert [r["id"] for r in rows] == [f"babbage-{i:02d}" for i in range(1, 41)]
    assert len({r["question"].strip() for r in rows}) == 40
    assert Counter(r["kind"] for r in rows) == {"single": 30, "multi": 4, "unanswerable": 6}
    assert sum(len(r["answers"]) for r in rows) == 52
    for row in rows:
        assert row["book"] == "babbage" and row["question"].strip()
        assert (row["kind"] == "unanswerable") == (not row["answers"])
        files = set()
        for fact in row["answers"]:
            assert fact["text"].strip() and fact["sources"]
            for ref in fact["sources"]:
                path = Path(ref["file"])
                assert path.parent == Path("babbage") and path.suffix == ".md"
                files.add(path)
                chapter = (ROOT / "vault" / path).read_text("utf-8")
                heading, body = chapter.split("\n\n", 1)
                assert heading == "# " + ref["heading"]
                assert ref["quote"].strip() and ref["quote"] in body, row["id"]
        assert (row["kind"] == "multi") == (len(files) > 1), row["id"]
