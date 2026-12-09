"""Typed objects of archivist.index (index.md; common.md: strict, frozen, extra forbidden,
tuples; D47)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from index_helpers import Location, expect_eq, ix, show


def base():
    return {"file": "a.md", "kind": "note", "text": "hello\n"}


def test_index_document_defaults():
    d = ix().IndexDocument(**base())
    expect_eq(base(), ("", None, "markdown", ()),
              (d.folder_summary, d.source_file, d.marker_kind, d.targets))


@pytest.mark.parametrize("kind", ["note", "companion", "entity", "folder_summary"])
def test_index_document_kinds_accepted(kind):
    d = ix().IndexDocument(**(base() | {"kind": kind}))
    expect_eq(kind, kind, d.kind)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "pdf"},
        {"marker_kind": "heading"},
        {"targets": ["b.md"]},  # list, not tuple (strict)
        {"text": None},
        {"extra_field": 1},
    ],
    ids=["bad-kind", "bad-marker", "list-targets", "none-text", "extra-field"],
)
def test_index_document_rejects_invalid(change):
    data = base() | change
    try:
        ix().IndexDocument(**data)
    except ValidationError:
        return
    except Exception as e:  # noqa: BLE001
        pytest.fail(show(data, "ValidationError", f"{type(e).__name__}: {e}"))
    pytest.fail(show(data, "ValidationError", "constructed without error"))


@pytest.mark.parametrize("missing", ["file", "kind", "text"])
def test_index_document_required_fields(missing):
    data = {k: v for k, v in base().items() if k != missing}
    with pytest.raises(ValidationError):
        ix().IndexDocument(**data)


def test_objects_frozen_and_compare_by_value():
    m = ix()
    d1 = m.IndexDocument(**base())
    d2 = m.IndexDocument(**base())
    expect_eq("IndexDocument equality", d1, d2)
    c = m.IndexedChunk(id="x", file="a.md", location=Location(heading="H"), text="t",
                       prepared="a.md |  | \nt")
    h = m.IndexHit(chunk=c, score=1.5, document=d1)
    for obj, field, value in ((d1, "text", "new"), (c, "text", "new"), (h, "score", 2.0)):
        try:
            setattr(obj, field, value)
        except (ValidationError, TypeError, AttributeError):
            continue
        pytest.fail(show((type(obj).__name__, field), "assignment rejected (frozen)",
                         getattr(obj, field)))


def test_hit_requires_typed_fields():
    m = ix()
    d = m.IndexDocument(**base())
    c = m.IndexedChunk(id="x", file="a.md", location=Location(), text="t", prepared="t")
    for data in ({"chunk": c, "score": 1.0}, {"chunk": c, "score": "1", "document": d}):
        try:
            m.IndexHit(**data)
        except ValidationError:
            continue
        pytest.fail(show(data, "ValidationError", "constructed"))
