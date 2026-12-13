"""Validate the offline D85 corpus and S-28 labels, without model inference."""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "fixtures" / "evaluation"
BOOKS = {"alice": 12, "fairnilee": 13}


def _rows(filename):
    return [json.loads(line) for line in (ROOT / filename).read_text(encoding="utf-8").splitlines()]


def _chapters():
    return {
        path.relative_to(ROOT / "vault").as_posix(): path.read_text(encoding="utf-8")
        for path in (ROOT / "vault").glob("*/*.md")
    }


def test_questions_have_verbatim_chapter_evidence():
    chapters = _chapters()
    assert Counter(path.split("/")[0] for path in chapters) == BOOKS
    rows = _rows("questions.jsonl")
    assert len({row["id"] for row in rows}) == len(rows) == 80
    assert len({row["question"] for row in rows}) == len(rows)
    for book in BOOKS:
        assert Counter(row["kind"] for row in rows if row["book"] == book) == {
            "single": 28, "multi": 8, "unanswerable": 4,
        }
    for row in rows:
        assert row["question"].strip(), row["id"]
        facts = row["answers"]
        if row["kind"] == "unanswerable":
            assert not facts, row["id"]
            continue
        assert facts, row["id"]
        source_groups = []
        for fact in facts:
            assert fact["text"].strip() and fact["sources"], row["id"]
            source_groups.append(set())
            for source in fact["sources"]:
                path = source["file"]
                assert path.startswith(row["book"] + "/"), (row["id"], path)
                heading, _, body = chapters[path].partition("\n")
                assert heading == "# " + source["heading"], (row["id"], path)
                assert source["quote"].strip() and source["quote"] in body, (row["id"], path)
                source_groups[-1].add(path)
        if row["kind"] == "multi":
            assert len(facts) >= 2 and any(
                a != b for i, group in enumerate(source_groups)
                for a in group for later in source_groups[i + 1:] for b in later
            ), row["id"]


def test_entity_labels_are_unique_and_grounded_in_their_chapters():
    chapters = _chapters()
    rows = _rows("entities.jsonl")
    assert len({(row["file"], row["name"].casefold()) for row in rows}) == len(rows)
    for book in BOOKS:
        assert len({row["file"] for row in rows if row["file"].startswith(book + "/")}) >= 6
    for row in rows:
        # Typography (Markdown emphasis and physical wrapping) is not part of a name.
        text = " ".join(re.sub(r"[_*]+", "", chapters[row["file"]]).split()).casefold()
        names = [row["name"], *row["aliases"]]
        assert len({name.casefold() for name in names}) == len(names), row
        for name in names:
            assert name.strip() and re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", text), row
