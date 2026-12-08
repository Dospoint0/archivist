"""Tests for archivist.types (docs/contracts/types.md)."""

from __future__ import annotations

import pydantic
import pytest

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

LOC = Location(heading="Tavern")
CIT = Citation(file="notes/session3.md", location=LOC)
CLAIM = Claim(text="Grimble gave the quest.", quote="Grimble gave us", source=CIT)


def fact(**kw):
    base = dict(
        entity="Grimble",
        kind="fact",
        text="Grimble gave the quest.",
        quote="Grimble gave us",
        source=CIT,
        date="2026-01-31",
        position=0,
    )
    base.update(kw)
    return Fact(**base)


# --- Location ---------------------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"heading": "Tavern"},
        {"heading": ""},
        {"page": 1},
        {"page": 250},
        {"timestamp": "00:00:00"},
        {"timestamp": "23:59:59"},
        {"timestamp": "99:59:59"},
    ],
)
def test_location_valid(kw):
    loc = Location(**kw)
    for name, value in kw.items():
        assert getattr(loc, name) == value


@pytest.mark.parametrize(
    "kw",
    [
        {"heading": "A", "page": 1},
        {"heading": "A", "timestamp": "00:00:01"},
        {"page": 1, "timestamp": "00:00:01"},
        {"heading": "A", "page": 1, "timestamp": "00:00:01"},
        {"page": 0},
        {"page": -3},
        {"page": True},
        {"page": 1.0},
        {"page": "1"},
        {"timestamp": "0:00:00"},
        {"timestamp": "00:60:00"},
        {"timestamp": "00:00:60"},
        {"timestamp": "00:00:00\n"},
        {"timestamp": "00:00"},
        {"timestamp": "000:00:00"},
        {"timestamp": "\u0661\u0662:00:00"},  # Arabic-Indic digits
        {"heading": 3},
        {"extra": 1},
    ],
)
def test_location_invalid(kw):
    with pytest.raises(pydantic.ValidationError):
        Location(**kw)


def test_location_frozen_and_value_equality():
    a, b = Location(page=3), Location(page=3)
    assert a == b and hash(a) == hash(b)
    assert Location(page=3) != Location(page=4)
    assert Location() != Location(heading="")
    with pytest.raises(pydantic.ValidationError):
        a.page = 4


# --- paths ------------------------------------------------------------------


@pytest.mark.parametrize(
    "path", ["", "/abs.md", "./a.md", "a/../b.md", "a//b.md", "a/", "a\0b"]
)
def test_bad_file_paths_rejected(path):
    with pytest.raises(pydantic.ValidationError):
        Citation(file=path, location=LOC)
    with pytest.raises(pydantic.ValidationError):
        Passage(file=path, location=LOC, text="t", score=1.0)
    with pytest.raises(pydantic.ValidationError):
        ExtractionResult(file=path, entities=(), facts=())


def test_file_path_nfc_normalised():
    decomposed = "cafe\u0301.md"
    c = Citation(file=decomposed, location=LOC)
    assert c.file == "caf\u00e9.md"
    assert c == Citation(file="caf\u00e9.md", location=LOC)


# --- Passage, Claim, answers ------------------------------------------------


def test_passage_fields():
    p = Passage(file="a.md", location=LOC, text="hello", score=0.5)
    assert (p.file, p.location, p.text, p.score) == ("a.md", LOC, "hello", 0.5)
    assert Passage(file="a.md", location=LOC, text="t", score=2).score == 2.0


@pytest.mark.parametrize(
    "kw",
    [
        {"score": "1.0"},
        {"score": True},
        {"text": None},
        {"text": b"bytes"},
        {"extra": 1},
    ],
)
def test_passage_invalid(kw):
    base = dict(file="a.md", location=LOC, text="t", score=1.0)
    base.update(kw)
    with pytest.raises(pydantic.ValidationError):
        Passage(**base)


def test_missing_field_raises():
    with pytest.raises(pydantic.ValidationError):
        Passage(file="a.md", location=LOC, text="t")
    with pytest.raises(pydantic.ValidationError):
        Claim(text="x", source=CIT)
    with pytest.raises(pydantic.ValidationError):
        Answer(summary="", claims=())


def test_sequences_must_be_tuples():
    with pytest.raises(pydantic.ValidationError):
        DraftAnswer(summary="s", claims=[CLAIM])
    with pytest.raises(pydantic.ValidationError):
        Entity(name="Grimble", type="person", aliases=["G"])
    assert DraftAnswer(summary="s", claims=(CLAIM,)).claims == (CLAIM,)


def test_answer_status_and_closest_note():
    a = Answer(summary="s", claims=(CLAIM,), status="verified")
    assert a.closest_note is None
    nf = Answer(summary="", claims=(), status="not_found", closest_note="x/y.md")
    assert nf.closest_note == "x/y.md"
    with pytest.raises(pydantic.ValidationError):
        Answer(summary="", claims=(), status="found")
    with pytest.raises(pydantic.ValidationError):
        Answer(summary="s", claims=(CLAIM,), status="partial", closest_note="x.md")
    with pytest.raises(pydantic.ValidationError):
        Answer(summary="", claims=(), status="not_found", closest_note="../x.md")


def test_answer_frozen():
    a = Answer(summary="s", claims=(CLAIM,), status="verified")
    with pytest.raises(pydantic.ValidationError):
        a.summary = "other"


# --- Entity, Fact, ExtractionResult ------------------------------------------


def test_entity_defaults():
    e = Entity(name="Grimble", type="person")
    assert e.aliases == ()
    assert Entity(name="Grimble", type="person", aliases=("G",)).aliases == ("G",)


def test_fact_valid():
    f = fact()
    assert f.date == "2026-01-31" and f.kind == "fact"
    m = fact(kind="mention", text="", quote="")
    assert m.kind == "mention"


@pytest.mark.parametrize(
    "kw",
    [
        {"kind": "other"},
        {"date": "2026-1-31"},
        {"date": "2026-02-30"},
        {"date": "2026-01-31T00:00:00"},
        {"date": "20260131"},
        {"position": -1},
        {"position": 1.0},
        {"position": "3"},
    ],
)
def test_fact_invalid(kw):
    with pytest.raises(pydantic.ValidationError):
        fact(**kw)


def test_extraction_result():
    r = ExtractionResult(
        file="notes/session3.md",
        entities=(Entity(name="Grimble", type="person"),),
        facts=(fact(),),
    )
    assert r.facts[0].source == CIT
    with pytest.raises(pydantic.ValidationError):
        ExtractionResult(file="a.md", entities=[], facts=())
