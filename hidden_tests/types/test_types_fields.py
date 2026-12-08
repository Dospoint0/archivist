"""archivist.types: declared fields, required/extra/wrong-typed fields (D47, D48, D51; P-61..P-66)."""

from __future__ import annotations

from typing import Any, Callable

import pytest
from pydantic import ValidationError

from archivist.types import (
    Answer,
    Citation,
    Claim,
    DraftAnswer,
    Entity,
    ExtractionResult,
    Fact,
    Location,
    Passage,
)

from types_helpers import expect_eq, expect_ok, expect_raises

VE = (ValidationError,)


# ---------------------------------------------------------------- valid inputs

def _loc() -> Location:
    return Location(heading="Tavern")


def _cit() -> Citation:
    return Citation(file="campaign/session3.md", location=_loc())


def _claim() -> Claim:
    return Claim(text="Grimble gave the quest.", quote="Grimble gave the party the quest", source=_cit())


def _entity() -> Entity:
    return Entity(name="Grimble", type="person", aliases=("The Gnome",))


def _fact() -> Fact:
    return Fact(entity="Grimble", kind="fact", text="Grimble gave the quest.",
                quote="Grimble gave the party the quest", source=_cit(),
                date="2026-12-08", position=42)


VALID: dict[str, tuple[type, Callable[[], dict[str, Any]]]] = {
    "Location": (Location, lambda: {"heading": "Tavern"}),
    "Citation": (Citation, lambda: {"file": "campaign/session3.md", "location": _loc()}),
    "Passage": (Passage, lambda: {"file": "campaign/session3.md", "location": _loc(),
                                  "text": "Grimble gave the party the quest.", "score": 0.75}),
    "Claim": (Claim, lambda: {"text": "Grimble gave the quest.",
                              "quote": "Grimble gave the party the quest", "source": _cit()}),
    "DraftAnswer": (DraftAnswer, lambda: {"summary": "Grimble.", "claims": (_claim(),)}),
    "Answer": (Answer, lambda: {"summary": "Grimble.", "claims": (_claim(),), "status": "verified",
                                "closest_note": None}),
    "Entity": (Entity, lambda: {"name": "Grimble", "type": "person", "aliases": ("The Gnome",)}),
    "Fact": (Fact, lambda: {"entity": "Grimble", "kind": "fact", "text": "Grimble gave the quest.",
                            "quote": "Grimble gave the party the quest", "source": _cit(),
                            "date": "2026-12-08", "position": 42}),
    "ExtractionResult": (ExtractionResult, lambda: {"file": "campaign/session3.md",
                                                    "entities": (_entity(),), "facts": (_fact(),)}),
}

DECLARED = {
    "Location": {"heading", "page", "timestamp"},
    "Citation": {"file", "location"},
    "Passage": {"file", "location", "text", "score"},
    "Claim": {"text", "quote", "source"},
    "DraftAnswer": {"summary", "claims"},
    "Answer": {"summary", "claims", "status", "closest_note"},
    "Entity": {"name", "type", "aliases"},
    "Fact": {"entity", "kind", "text", "quote", "source", "date", "position"},
    "ExtractionResult": {"file", "entities", "facts"},
}

REQUIRED = {
    "Location": set(),
    "Citation": {"file", "location"},
    "Passage": {"file", "location", "text", "score"},
    "Claim": {"text", "quote", "source"},
    "DraftAnswer": {"summary", "claims"},
    "Answer": {"summary", "claims", "status"},
    "Entity": {"name", "type"},
    "Fact": {"entity", "kind", "text", "quote", "source", "date", "position"},
    "ExtractionResult": {"file", "entities", "facts"},
}

DEFAULTS = [
    ("Location", "heading", None),
    ("Location", "page", None),
    ("Location", "timestamp", None),
    ("Answer", "closest_note", None),
    ("Entity", "aliases", ()),
]

# (model, field, wrong value)
WRONG = [
    ("Citation", "file", 5),
    ("Citation", "file", None),
    ("Citation", "file", b"campaign/session3.md"),
    ("Citation", "location", "Tavern"),
    ("Citation", "location", None),
    ("Passage", "file", 3),
    ("Passage", "location", "page 3"),
    ("Passage", "text", None),
    ("Passage", "text", b"bytes"),
    ("Passage", "text", 1),
    ("Passage", "score", "0.5"),
    ("Passage", "score", None),
    ("Claim", "text", None),
    ("Claim", "text", 7),
    ("Claim", "quote", None),
    ("Claim", "quote", ["Grimble", "gave"]),
    ("Claim", "source", "campaign/session3.md#Tavern"),
    ("Claim", "source", None),
    ("DraftAnswer", "summary", None),
    ("DraftAnswer", "summary", 1),
    ("DraftAnswer", "claims", "Grimble gave the quest."),
    ("DraftAnswer", "claims", ("not a claim",)),
    ("DraftAnswer", "claims", None),
    ("Answer", "summary", None),
    ("Answer", "claims", ("not a claim",)),
    ("Answer", "status", "done"),
    ("Answer", "status", "Verified"),
    ("Answer", "status", "not found"),
    ("Answer", "status", None),
    ("Answer", "closest_note", 5),
    ("Answer", "closest_note", ("a.md",)),
    ("Entity", "name", None),
    ("Entity", "name", 1),
    ("Entity", "type", None),
    ("Entity", "aliases", "The Gnome"),
    ("Entity", "aliases", (1, 2)),
    ("Entity", "aliases", None),
    ("Fact", "entity", None),
    ("Fact", "kind", "Fact"),
    ("Fact", "kind", "note"),
    ("Fact", "kind", None),
    ("Fact", "text", None),
    ("Fact", "quote", None),
    ("Fact", "source", "campaign/session3.md"),
    ("Fact", "date", None),
    ("Fact", "date", 20261208),
    ("Fact", "position", "42"),
    ("Fact", "position", 4.2),
    ("Fact", "position", None),
    ("ExtractionResult", "file", None),
    ("ExtractionResult", "entities", ("Grimble",)),
    ("ExtractionResult", "facts", ("a fact",)),
    ("ExtractionResult", "entities", None),
]

# Sequence fields must be tuples; strict models reject lists (common.md).
LIST_FOR_TUPLE = [
    ("DraftAnswer", "claims"),
    ("Answer", "claims"),
    ("Entity", "aliases"),
    ("ExtractionResult", "entities"),
    ("ExtractionResult", "facts"),
]


def _build(name: str, kwargs: dict[str, Any]):
    cls, _ = VALID[name]
    return cls(**kwargs)


# --------------------------------------------------------------------- tests

@pytest.mark.parametrize("name", list(VALID))
def test_valid_object_builds_and_keeps_values(name):
    cls, make = VALID[name]
    kwargs = make()
    obj = expect_ok(lambda: cls(**kwargs), f"{name}(**{kwargs!r})")
    actual = {k: getattr(obj, k) for k in kwargs}
    expect_eq(f"{name}(**{kwargs!r})", kwargs, actual)


@pytest.mark.parametrize("name", list(VALID))
def test_declared_field_names(name):
    cls, _ = VALID[name]
    expect_eq(f"{name}.model_fields", DECLARED[name], set(cls.model_fields))


@pytest.mark.parametrize(
    "name,field", [(n, f) for n in REQUIRED for f in sorted(REQUIRED[n])]
)
def test_missing_required_field_is_rejected(name, field):
    kwargs = VALID[name][1]()
    del kwargs[field]
    expect_raises(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})  # missing {field!r}", VE)


@pytest.mark.parametrize("name,field,expected", DEFAULTS)
def test_optional_field_default(name, field, expected):
    kwargs = VALID[name][1]()
    kwargs.pop(field, None)
    obj = expect_ok(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})")
    expect_eq(f"{name}(**{kwargs!r}).{field}", expected, getattr(obj, field))


@pytest.mark.parametrize("name", list(VALID))
def test_extra_field_is_rejected(name):
    kwargs = VALID[name][1]()
    kwargs["unexpected_field"] = "x"
    expect_raises(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})", VE)


@pytest.mark.parametrize("name,field,value", WRONG)
def test_wrong_typed_field_is_rejected(name, field, value):
    kwargs = VALID[name][1]()
    kwargs[field] = value
    expect_raises(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})  # {field}={value!r}", VE)


@pytest.mark.parametrize("name,field", LIST_FOR_TUPLE)
def test_list_for_tuple_field_is_rejected(name, field):
    kwargs = VALID[name][1]()
    kwargs[field] = list(kwargs[field])
    expect_raises(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})  # list for {field}", VE)


@pytest.mark.parametrize("name,field", LIST_FOR_TUPLE)
def test_tuple_fields_accept_empty_tuple(name, field):
    kwargs = VALID[name][1]()
    kwargs[field] = ()
    obj = expect_ok(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})")
    expect_eq(f"{name}(**{kwargs!r}).{field}", (), getattr(obj, field))


@pytest.mark.parametrize("status", ["verified", "partial", "not_found"])
def test_answer_accepts_each_status(status):
    kwargs = VALID["Answer"][1]() | {"status": status}
    obj = expect_ok(lambda: Answer(**kwargs), f"Answer(**{kwargs!r})")
    expect_eq(f"Answer(**{kwargs!r}).status", status, obj.status)


def test_answer_not_found_with_closest_note():
    kwargs = {"summary": "", "claims": (), "status": "not_found", "closest_note": "campaign/npcs.md"}
    obj = expect_ok(lambda: Answer(**kwargs), f"Answer(**{kwargs!r})")
    expect_eq(f"Answer(**{kwargs!r}).closest_note", "campaign/npcs.md", obj.closest_note)


@pytest.mark.parametrize("kind,text,quote", [("fact", "Grimble died.", "Grimble died"),
                                             ("mention", "", ""),
                                             ("mention", "", "Grimble")])
def test_fact_accepts_each_kind(kind, text, quote):
    kwargs = VALID["Fact"][1]() | {"kind": kind, "text": text, "quote": quote}
    obj = expect_ok(lambda: Fact(**kwargs), f"Fact(**{kwargs!r})")
    expect_eq(f"Fact(**{kwargs!r}) -> (kind, text, quote)", (kind, text, quote),
              (obj.kind, obj.text, obj.quote))


def test_passage_with_each_location_kind():
    for loc in (Location(), Location(heading="Tavern"), Location(page=4), Location(timestamp="00:12:34")):
        kwargs = {"file": "a/b.pdf.md", "location": loc, "text": "x", "score": -1.5}
        obj = expect_ok(lambda: Passage(**kwargs), f"Passage(**{kwargs!r})")
        expect_eq(f"Passage(**{kwargs!r}).location", loc, obj.location)


@pytest.mark.parametrize("name", ["Citation", "Passage", "ExtractionResult"])
@pytest.mark.parametrize("file", ["", "./campaign/session3.md", "/campaign/session3.md"],
                         ids=["vault-root", "leading-dot-slash", "absolute"])
def test_file_rejects_nonconforming_vault_path(name, file):
    kwargs = VALID[name][1]() | {"file": file}
    expect_raises(lambda: _build(name, kwargs), f"{name}(**{kwargs!r})", VE)


@pytest.mark.parametrize("name", ["Citation", "Passage", "ExtractionResult"])
@pytest.mark.parametrize("file", ["Session3.md", "Campaign/Café/日記.md"])
def test_valid_vault_file_preserves_spelling(name, file):
    kwargs = VALID[name][1]() | {"file": file}
    desc = f"{name}(**{kwargs!r})"
    obj = expect_ok(lambda: _build(name, kwargs), desc)
    expect_eq(f"{desc}.file", file, obj.file)


@pytest.mark.parametrize("name", ["Citation", "Passage", "ExtractionResult"])
def test_file_cannot_store_non_nfc_spelling(name):
    # Common specifies the stored form, not whether non-NFC input is normalized or rejected.
    kwargs = VALID[name][1]() | {"file": "Campaign/Cafe\u0301.md"}
    try:
        obj = _build(name, kwargs)
    except ValidationError:
        return
    expect_eq(f"{name}(**{kwargs!r}).file", "Campaign/Café.md", obj.file)


def test_non_ascii_strings_kept_verbatim():
    kwargs = {"text": "Ünïcödé „Straße“ — Москва 東京", "quote": "„Straße“ — Москва 東京",
              "source": Citation(file="notes/Ärger/日記.md", location=Location(heading="Überschrift"))}
    obj = expect_ok(lambda: Claim(**kwargs), f"Claim(**{kwargs!r})")
    expect_eq(f"Claim(**{kwargs!r})", (kwargs["text"], kwargs["quote"], "notes/Ärger/日記.md", "Überschrift"),
              (obj.text, obj.quote, obj.source.file, obj.source.location.heading))
