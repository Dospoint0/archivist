"""archivist.types: immutability, value equality and tuple fields (D47, common.md)."""

from __future__ import annotations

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

from types_helpers import expect_eq, expect_raises, expect_true

MUTATION_ERRORS = (ValidationError, TypeError, AttributeError)


def make_all():
    """Fresh, independently built objects of every type (same values on every call)."""
    loc = Location(heading="Tavern")
    cit = Citation(file="campaign/session3.md", location=Location(heading="Tavern"))
    claim = Claim(text="Grimble gave the quest.", quote="Grimble gave the party the quest",
                  source=Citation(file="campaign/session3.md", location=Location(heading="Tavern")))
    claim2 = Claim(text="It was raining.", quote="rain fell all night",
                   source=Citation(file="campaign/session3.md", location=Location(page=2)))
    entity = Entity(name="Grimble", type="person", aliases=("Gnome", "The Gnome"))
    fact = Fact(entity="Grimble", kind="fact", text="Grimble gave the quest.",
                quote="Grimble gave the party the quest",
                source=Citation(file="campaign/session3.md", location=Location(heading="Tavern")),
                date="2026-12-08", position=42)
    return {
        "Location": (loc, "heading", "Other"),
        "Citation": (cit, "file", "other.md"),
        "Passage": (Passage(file="campaign/session3.md", location=Location(page=3),
                            text="Grimble gave the party the quest.", score=0.5), "score", 0.9),
        "Claim": (claim, "quote", "other quote here"),
        "DraftAnswer": (DraftAnswer(summary="Grimble.", claims=(claim, claim2)), "summary", "x"),
        "Answer": (Answer(summary="Grimble.", claims=(claim, claim2), status="partial"), "status",
                   "verified"),
        "Entity": (entity, "name", "Bob"),
        "Fact": (fact, "position", 7),
        "ExtractionResult": (ExtractionResult(file="campaign/session3.md", entities=(entity,),
                                              facts=(fact,)), "file", "x.md"),
    }


NAMES = list(make_all())


@pytest.mark.parametrize("name", NAMES)
def test_field_assignment_is_rejected(name):
    obj, field, new = make_all()[name]
    before = getattr(obj, field)

    def mutate():
        setattr(obj, field, new)

    expect_raises(mutate, f"{name}: obj.{field} = {new!r}  (obj={obj!r})", MUTATION_ERRORS)
    expect_eq(f"{name}.{field} after rejected assignment", before, getattr(obj, field))


@pytest.mark.parametrize("name", NAMES)
def test_new_attribute_is_rejected(name):
    obj, _, _ = make_all()[name]

    def mutate():
        obj.brand_new_attribute = 1

    expect_raises(mutate, f"{name}: obj.brand_new_attribute = 1", MUTATION_ERRORS)


@pytest.mark.parametrize("name", NAMES)
def test_equal_values_compare_equal(name):
    a = make_all()[name][0]
    b = make_all()[name][0]
    expect_true(f"{a!r} == {b!r}", "True (separately built, same values)", a == b, a == b)
    expect_true(f"{a!r} is not {b!r}", "distinct objects", a is not b, a is b)


@pytest.mark.parametrize("name", NAMES)
def test_different_values_compare_unequal(name):
    obj, field, new = make_all()[name]
    cls = type(obj)
    data = {k: getattr(obj, k) for k in cls.model_fields}
    data[field] = new
    other = cls(**data)
    expect_true(f"{obj!r} != {other!r}", f"True (field {field!r} differs)", obj != other, obj != other)


@pytest.mark.parametrize(
    "a,b",
    [
        (Location(heading="Tavern"), Location(heading="tavern")),
        (Location(heading="Tavern"), Location()),
        (Location(page=1), Location(page=2)),
        (Location(timestamp="00:00:01"), Location(timestamp="00:00:02")),
        (Location(page=1), Location()),
    ],
)
def test_location_differences(a, b):
    expect_true(f"{a!r} != {b!r}", True, a != b, a != b)


def test_nested_difference_makes_parents_unequal():
    a = Citation(file="n.md", location=Location(heading="A"))
    b = Citation(file="n.md", location=Location(heading="B"))
    expect_true(f"{a!r} != {b!r}", True, a != b, a != b)
    ca = Claim(text="t", quote="q q q", source=a)
    cb = Claim(text="t", quote="q q q", source=b)
    expect_true(f"{ca!r} != {cb!r}", True, ca != cb, ca != cb)


def test_tuple_order_matters_for_equality():
    c1 = Claim(text="one", quote="one one one", source=Citation(file="a.md", location=Location()))
    c2 = Claim(text="two", quote="two two two", source=Citation(file="a.md", location=Location()))
    a = DraftAnswer(summary="s", claims=(c1, c2))
    b = DraftAnswer(summary="s", claims=(c2, c1))
    expect_true(f"{a!r} != {b!r}", True, a != b, a != b)


@pytest.mark.parametrize("name", ["Location", "Citation", "Passage", "Claim"])
def test_equal_objects_hash_equal(name):
    a = make_all()[name][0]
    b = make_all()[name][0]
    try:
        ha, hb = hash(a), hash(b)
    except TypeError as e:
        pytest.fail(f"\n  input:    hash({a!r})\n  expected: hashable (frozen model)\n  actual:   TypeError: {e}")
    expect_eq(f"hash({a!r}) vs hash({b!r})", ha, hb)
    expect_eq(f"len({{{a!r}, {b!r}}})", 1, len({a, b}))


@pytest.mark.parametrize(
    "name,field",
    [("DraftAnswer", "claims"), ("Answer", "claims"), ("Entity", "aliases"),
     ("ExtractionResult", "entities"), ("ExtractionResult", "facts")],
)
def test_sequence_fields_are_tuples(name, field):
    obj = make_all()[name][0]
    value = getattr(obj, field)
    expect_eq(f"type({name}.{field})", tuple, type(value))


def test_nested_objects_are_also_immutable():
    ans = make_all()["Answer"][0]

    def mutate():
        ans.claims[0].source.location.heading = "Elsewhere"

    expect_raises(mutate, "answer.claims[0].source.location.heading = 'Elsewhere'", MUTATION_ERRORS)
    expect_eq("answer.claims[0].source.location.heading", "Tavern", ans.claims[0].source.location.heading)
