"""Review round 1 extraction rules (P-128 to P-130), black-box with scripted fake models.

P-128 entity grounding, P-129 alias grounding and alias-aware corrections,
P-130 response allowance, split-and-retry on invalid JSON, determinism.
"""

import json
import re
from typing import NamedTuple

import pytest

from archivist.extraction import (
    ExcludedAssociation,
    ExtractionSource,
    SourceSpan,
    extract_entities,
)
from archivist.types import Citation, Entity, ExtractionResult, Fact, Location


class Call(NamedTuple):
    system: str
    user: str
    schema: dict
    max_tokens: int


class FakeModel:
    def __init__(self, respond, *, context_tokens=100_000, count=None):
        self.respond = respond
        self.context_tokens = context_tokens
        self.count = count or (lambda system, user: len(system) + len(user))
        self.calls: list[Call] = []

    def count_messages(self, system, user):
        return self.count(system, user)

    def complete_json(self, system, user, *, schema, max_tokens):
        call = Call(system, user, schema, max_tokens)
        self.calls.append(call)
        return self.respond(call)


def check(inputs, expected, actual):
    assert actual == expected, f"input={inputs!r}\nexpected={expected!r}\nactual={actual!r}"


def outcome(fn):
    try:
        return fn()
    except Exception as error:  # noqa: BLE001 - the error is the observed value
        return error


def report(*entities):
    return json.dumps({"entities": list(entities)})


def record(name, entity_type, *mentions, aliases=()):
    return {"name": name, "type": entity_type, "aliases": list(aliases), "mentions": list(mentions)}


def mention(quote, text="", kind="mention"):
    return {"kind": kind, "text": text, "quote": quote}


def fact(text, quote):
    return mention(quote, text, "fact")


def span(text, position=0, **location):
    return SourceSpan(text=text, position=position, location=Location(**location))


def source(*spans, file="Tavern/Night.md"):
    return ExtractionSource(file=file, date="2025-03-14", spans=spans)


def grounded(note, part, name, quote, text="", kind="mention"):
    return Fact(
        entity=name, kind=kind, text=text, quote=quote,
        source=Citation(file=note.file, location=part.location), date=note.date,
        position=part.position + part.text.index(quote),
    )


def result(note, entities=(), facts=()):
    return ExtractionResult(file=note.file, entities=tuple(entities), facts=tuple(facts))


def normalized(value):
    """Entity order inside a result is not specified; facts keep their order."""
    if isinstance(value, ExtractionResult):
        return (value.file, tuple(sorted(value.entities, key=lambda e: (e.name.casefold(), e.type))), value.facts)
    return value


def messages(call):
    return call.system + "\n" + call.user


# --------------------------------------------------------------------------- P-128

MARA = "Mara walked to the inn."


@pytest.mark.parametrize(
    "stray",
    [
        record("Gandalf", "person", mention("the")),
        record("Gandalf", "wizard", fact("Gandalf walked to the inn.", MARA)),
        record("Gandalf", "wizard", mention("the inn"), aliases=("Mithrandir",)),
        record("Mar", "person", mention(MARA)),
    ],
    ids=["name-absent-mention-the", "name-absent-fact", "ungrounded-alias-cannot-rescue", "substring-not-word"],
)
def test_entity_whose_name_never_occurs_in_source_is_dropped(stray):
    part = span(MARA, 5, heading="Road")
    note = source(part)
    raw = report(stray, record("Mara", "person", mention(MARA)))
    expected = result(note, [Entity(name="Mara", type="person")], [grounded(note, part, "Mara", MARA)])
    check((note, raw), normalized(expected), normalized(outcome(lambda: extract_entities(note, FakeModel(lambda _: raw)))))


def test_only_ungrounded_entity_gives_empty_result():
    part = span(MARA)
    note = source(part)
    raw = report(record("Gandalf", "person", mention("the")))
    check((note, raw), result(note), outcome(lambda: extract_entities(note, FakeModel(lambda _: raw))))


def test_mention_quote_must_contain_name_or_kept_alias():
    inn = span("Mara walked to the inn. The inn was quiet. Later, MARA sang.", 0, heading="Inn")
    night = span("Toby slept by the fire.", 80, heading="Night")
    note = source(inn, night)

    def respond(call):
        if "The inn was quiet" in messages(call):
            return report(
                # Earlier mention lacks the name: rejected; later one (case differs) is kept.
                record("Mara", "person", mention("The inn was quiet."), mention("Later, MARA sang.")),
                # "Inn" occurs in the source, but its only mention does not contain it.
                record("Inn", "place", mention("Later, MARA sang.")),
            )
        if "Toby slept" in messages(call):
            return report(
                # Grounded only through its alias; the mention contains the alias.
                record("Tobias", "person", mention("Toby slept by the fire."), aliases=("Toby",)),
                record("Rowan", "person", mention("Toby slept by the fire.")),
            )
        return report()

    model = FakeModel(respond)
    expected = result(
        note,
        [Entity(name="Mara", type="person"), Entity(name="Tobias", type="person", aliases=("Toby",))],
        [grounded(note, inn, "Mara", "Later, MARA sang."), grounded(note, night, "Tobias", "Toby slept by the fire.")],
    )
    check(note, normalized(expected), normalized(outcome(lambda: extract_entities(note, model))))


PRONOUN = "She paid the keeper in silver."


@pytest.mark.parametrize("layout", ["grounded-in-other-span", "grounded-in-same-span", "never-named", "pronoun-mention"])
def test_pronoun_fact_quote_needs_entity_grounded_somewhere_in_source(layout):
    if layout == "grounded-in-same-span":
        spans = (span(f"{MARA} {PRONOUN}", 10, heading="Arrival"),)
    elif layout == "never-named":
        spans = (span(PRONOUN, 10, heading="Payment"),)
    else:
        spans = (span(MARA, 10, heading="Arrival"), span(PRONOUN, 60, heading="Payment"))
    note = source(*spans)
    paid = mention(PRONOUN) if layout == "pronoun-mention" else fact("Mara paid the keeper in silver.", PRONOUN)

    def respond(call):
        # The model reports Mara only from the pronoun sentence; never from the naming sentence.
        return report(record("Mara", "person", paid)) if PRONOUN in messages(call) else report()

    if layout in {"grounded-in-other-span", "grounded-in-same-span"}:
        expected = result(note, [Entity(name="Mara", type="person")],
                          [grounded(note, spans[-1], "Mara", PRONOUN, "Mara paid the keeper in silver.", "fact")])
    else:
        expected = result(note)
    check((layout, note), expected, outcome(lambda: extract_entities(note, FakeModel(respond))))


# --------------------------------------------------------------------------- P-129

def test_ungrounded_aliases_are_dropped():
    bar = span("Grimble the innkeeper, known as Old Grim, poured ale.", 0, heading="Bar")
    crowd = span("Regulars shout for the Barkeep.", 70, heading="Crowd")
    note = source(bar, crowd)
    aliases = ("Grim Reaper", "Old Grim", "Grimbo", "Grimb", "Barkeep", "Grimble")

    def respond(call):
        if "Grimble the innkeeper" in messages(call):
            return report(record("Grimble", "person", fact("Grimble poured ale.", bar.text), aliases=aliases))
        return report()

    expected = result(
        note, [Entity(name="Grimble", type="person", aliases=("Barkeep", "Old Grim"))],
        [grounded(note, bar, "Grimble", bar.text, "Grimble poured ale.", "fact")],
    )
    check((note, aliases), normalized(expected), normalized(outcome(lambda: extract_entities(note, FakeModel(respond)))))


GATE = "Old Grim, whom some call Grimble, keeps the gate."


@pytest.mark.parametrize(
    ("rule", "suppressed"),
    [
        (ExcludedAssociation(entity="Grimble"), True),
        (ExcludedAssociation(entity="GRIMBLE"), True),
        (ExcludedAssociation(entity="grimble", type="Person"), True),
        (ExcludedAssociation(entity="Grimble", type="place"), False),
    ],
    ids=["full-by-alias", "full-by-alias-casefold", "typed-by-alias", "other-type-untouched"],
)
def test_full_suppression_rule_matches_through_alias(rule, suppressed):
    part = span(GATE, 4, heading="Gate")
    note = source(part)
    raw = report(record("Old Grim", "person", fact("Old Grim keeps the gate.", GATE), aliases=("Grimble",)))
    model = FakeModel(lambda _: raw)
    expected = result(note) if suppressed else result(
        note, [Entity(name="Old Grim", type="person", aliases=("Grimble",))],
        [grounded(note, part, "Old Grim", GATE, "Old Grim keeps the gate.", "fact")],
    )
    check((note, rule, raw), expected, outcome(lambda: extract_entities(note, model, exclude=(rule,))))


def test_removed_pairing_via_name_drops_alias():
    part = span(GATE, 4)
    note = source(part)
    raw = report(record("Old Grim", "person", fact("Old Grim keeps the gate.", GATE), aliases=("Grimble",)))
    rule = ExcludedAssociation(entity="old grim", alias="GRIMBLE")
    expected = result(note, [Entity(name="Old Grim", type="person")],
                      [grounded(note, part, "Old Grim", GATE, "Old Grim keeps the gate.", "fact")])
    check((note, rule, raw), expected, outcome(lambda: extract_entities(note, FakeModel(lambda _: raw), exclude=(rule,))))


@pytest.mark.parametrize(
    ("rule", "aliases"),
    [
        (ExcludedAssociation(entity="Barkeep", alias="Old Grim"), ("Barkeep",)),
        (ExcludedAssociation(entity="Old Grim", alias="Barkeep"), ("Old Grim",)),
        (ExcludedAssociation(entity="Old Grim"), None),
    ],
    ids=["pairing-between-two-aliases", "pairing-other-direction", "full-by-second-alias"],
)
def test_rule_matched_through_one_alias_removes_another(rule, aliases):
    text = "Grimble, the Barkeep also called Old Grim, keeps the gate."
    part = span(text, 9, heading="Gate")
    note = source(part)
    raw = report(record("Grimble", "person", fact("Grimble keeps the gate.", text), aliases=("Old Grim", "Barkeep")))
    expected = result(note) if aliases is None else result(
        note, [Entity(name="Grimble", type="person", aliases=aliases)],
        [grounded(note, part, "Grimble", text, "Grimble keeps the gate.", "fact")],
    )
    check((note, rule, raw), expected, outcome(lambda: extract_entities(note, FakeModel(lambda _: raw), exclude=(rule,))))


def test_removed_pairing_cannot_return_through_alias():
    """The user removed the Grimble–Old Grim pairing; the model reports it the other way round."""
    lead = "Grimble waved."
    part = span(f"{lead} {GATE}", 0, heading="Gate")
    note = source(part)
    raw = report(
        record("Grimble", "person", mention(lead)),
        record("Old Grim", "person", fact("Old Grim keeps the gate.", GATE), aliases=("Grimble",)),
    )
    rule = ExcludedAssociation(entity="Grimble", alias="Old Grim")
    actual = outcome(lambda: extract_entities(note, FakeModel(lambda _: raw), exclude=(rule,)))
    check((note, rule, raw), True, isinstance(actual, ExtractionResult))
    paired = [
        entity for entity in actual.entities
        if {"grimble", "old grim"} <= {name.casefold() for name in (entity.name, *entity.aliases)}
    ]
    check((note, rule, raw, "entities naming both Grimble and Old Grim"), [], paired)
    names = {entity.name for entity in actual.entities}
    check((note, rule, raw, "facts must belong to output entities"), True, all(f.entity in names for f in actual.facts))


# --------------------------------------------------------------------------- P-130

@pytest.mark.parametrize("context", [1100, 2000, 4096, 4100, 8192, 100_000])
def test_response_allowance_is_max_1024_or_quarter_context(context):
    part = span(MARA, 3)
    note = source(part)
    model = FakeModel(lambda _: report(record("Mara", "person", mention(MARA))),
                      context_tokens=context, count=lambda system, user: 50)
    actual = outcome(lambda: extract_entities(note, model))
    expected_allowance = max(1024, context // 4)
    check((note, context), result(note, [Entity(name="Mara", type="person")], [grounded(note, part, "Mara", MARA)]), actual)
    check((note, context, "calls made"), True, bool(model.calls))
    for call in model.calls:
        check((context, "max_tokens"), expected_allowance, call.max_tokens)
        check((context, "prompt + allowance <= context"), True, 50 + call.max_tokens <= context)


UNIT = re.compile(r"ZXQ[a-z]+ZQX")
WORDS = ("alfa", "echo", "golf", "kilo", "lima", "mike", "papa", "zulu")  # equal length: middle is well defined
UNITS = [f"ZXQ{word}ZQX" for word in WORDS]


def units_in(call):
    return UNIT.findall(messages(call))


def per_unit_report(window):
    return report(*(record(unit, "item", mention(unit)) for unit in window))


def test_windows_sized_for_allowance_with_large_context():
    units = [f"ZXQ{word}ZQX" for word in WORDS + ("oscar", "quebec", "sierra", "tango")]
    part = span(" ".join(units), 40, page=2)
    note = source(part)
    # allowance = 8000 // 4 = 2000, so the prompt may use 6000: at most five units (11 + 5000).
    model = FakeModel(lambda call: report(record(units_in(call)[0], "item", mention(units_in(call)[0])))
                      if units_in(call) else report(),
                      context_tokens=8000, count=lambda system, user: 11 + 1000 * len(UNIT.findall(system + "\n" + user)))
    actual = outcome(lambda: extract_entities(note, model))
    windows = [units_in(call) for call in model.calls]
    check((note, "windows"), [units[0:5], units[5:10], units[10:12]], windows)
    for call in model.calls:
        check(("max_tokens", call.max_tokens), (2000, True),
              (call.max_tokens, model.count(call.system, call.user) + call.max_tokens <= model.context_tokens))
    firsts = units[::5]
    expected = result(note, [Entity(name=u, type="item") for u in firsts], [grounded(note, part, u, u) for u in firsts])
    check(note, normalized(expected), normalized(actual))


@pytest.mark.parametrize(
    "bad",
    ['{"entities": [{"name": "ZXQ', "", '{"entities": []} trailing'],
    ids=["cut-off", "empty", "trailing-junk"],
)
def test_invalid_json_splits_window_at_middle_and_retries(bad):
    part = span(" ".join(UNITS), 33, heading="Roll call")
    note = source(part)

    def respond(call):
        window = units_in(call)
        return bad if len(window) > 2 else per_unit_report(window)

    model = FakeModel(respond)
    actual = outcome(lambda: extract_entities(note, model))
    expected = result(note, [Entity(name=u, type="item") for u in UNITS], [grounded(note, part, u, u) for u in UNITS])
    check((note, bad), normalized(expected), normalized(actual))
    windows = [units_in(call) for call in model.calls]
    check((note, bad, "first window is the whole span"), UNITS, windows[0] if windows else None)
    check((note, bad, "window sizes (8 -> 4+4 -> 2+2+2+2)"), [2, 2, 2, 2, 4, 4, 8], sorted(len(w) for w in windows))
    accepted = sorted((w for w in windows if len(w) <= 2), key=lambda w: UNITS.index(w[0]) if w else -1)
    check((note, bad, "accepted windows cover the span once, in order"), UNITS, [u for w in accepted for u in w])
    for call in model.calls:
        check((bad, "max_tokens"), 25_000, call.max_tokens)


def test_invalid_json_at_minimum_window_raises():
    part = span(" ".join(UNITS), 33)
    note = source(part)
    model = FakeModel(lambda call: '{"entities": [{"name": "Z')
    actual = outcome(lambda: extract_entities(note, model))
    windows = [units_in(call) for call in model.calls]
    check((note, "raises with message", windows), (True, True),
          (isinstance(actual, Exception), bool(str(actual).strip())))
    check((note, "retried on smaller windows", windows), True,
          len(model.calls) >= 2 and min(len(w) for w in windows) < len(UNITS))
    check((note, "depth <= 4 bounds calls", len(model.calls)), True, len(model.calls) <= 1 + 2 + 4 + 8 + 16)


def test_one_persistently_failing_window_raises_even_if_others_succeed():
    # The poison word is one repeated character, so any fragment of it (even a
    # codepoint-level split) still makes the model fail.
    poison = "\u00a7" * 10
    part = span(" ".join(UNITS[:3] + [poison] + UNITS[3:]), 33)
    note = source(part)

    def respond(call):
        window = units_in(call)
        text = messages(call)
        return '{"entities": [' if ("\u00a7" in text or "\\u00a7" in text) else per_unit_report(window)

    model = FakeModel(respond)
    actual = outcome(lambda: extract_entities(note, model))
    check((note, poison, [units_in(c) for c in model.calls]), (True, True),
          (isinstance(actual, Exception), len(model.calls) >= 2))


def _deterministic_case():
    roll = span(" ".join(UNITS), 0, heading="Roll call")
    tavern = span(f"{MARA} {PRONOUN} Old Grim, called Grimble, nodded.", 120, heading="Tavern")
    note = source(roll, tavern)

    def respond(call):
        window = units_in(call)
        if window:
            return '{"entities": [' if len(window) > 2 else per_unit_report(window)
        if PRONOUN in messages(call):
            return report(
                record("Mara", "person", fact("Mara paid in silver.", PRONOUN), mention(MARA)),
                record("Old Grim", "person", mention("Old Grim, called Grimble, nodded."), aliases=("Grimble", "Ghost")),
                record("Gandalf", "person", mention("the")),
            )
        return report()

    return note, respond


def test_results_and_calls_are_deterministic():
    runs = []
    for _ in range(3):
        note, respond = _deterministic_case()
        model = FakeModel(respond)
        rule = ExcludedAssociation(entity="Ghost")
        actual = outcome(lambda: extract_entities(note, model, exclude=(rule,)))
        transcript = [(c.system, c.user, json.dumps(c.schema, sort_keys=True), c.max_tokens) for c in model.calls]
        runs.append((actual, transcript))
    check("three identical runs: results", [runs[0][0]] * 3, [run[0] for run in runs])
    check("three identical runs: model calls", [runs[0][1]] * 3, [run[1] for run in runs])
    check("result is an ExtractionResult", True, isinstance(runs[0][0], ExtractionResult))
