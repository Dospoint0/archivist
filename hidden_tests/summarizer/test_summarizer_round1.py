"""Review round 1 summarizer rule P-131: items cut to fit are marked truncated."""

import json
import re

import pytest

from archivist.summarizer import SummaryItem, summarize_entity, summarize_folder
from archivist.types import Citation, Entity, Fact, Location


FOLDER = "Campaign/Act 1"
ENTITY = Entity(name="Iris Vale", type="person")
REPLY = '{"summary":"The beacon is ready."}'


def check(given, expected, actual):
    assert actual == expected, f"input={given!r}; expected={expected!r}; actual={actual!r}"


class FakeModel:
    def __init__(self, *, context_tokens=100_000, cost=None):
        self.context_tokens = context_tokens
        self.cost = cost or (lambda system, user: len(system) + len(user) + 12)
        self.completions = []

    def count_messages(self, system, user):
        return self.cost(system, user)

    def complete_json(self, system, user, *, schema, max_tokens):
        self.completions.append((system, user, schema, max_tokens))
        return REPLY


def fact(path, text, date):
    return Fact(entity=ENTITY.name, kind="fact", text=text, quote="Original source quote.",
                source=Citation(file=path, location=Location()), date=date, position=0)


def case(mode, texts):
    if mode == "folder":
        return summarize_folder, FOLDER, tuple(
            SummaryItem(path=f"{FOLDER}/{i}.md", text=text) for i, text in enumerate(texts, 1)
        )
    # Dates descend with i, so latest-first order equals input order.
    return summarize_entity, ENTITY, tuple(
        fact(f"{i}.md", text, f"2026-01-{10 - i:02}") for i, text in enumerate(texts, 1)
    )


def run(mode, texts, model):
    summarize, subject, evidence = case(mode, texts)
    given = (mode, evidence, model.context_tokens)
    try:
        answer = summarize(subject, evidence, model)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"input={given!r}; expected=successful summarization; actual={type(exc).__name__}: {exc}",
                    pytrace=False)
    check(given, "The beacon is ready.", answer)
    check((given, "completions"), 1, len(model.completions))
    system, user, _, _ = model.completions[0]
    try:
        data = json.loads(user)
    except ValueError:
        pytest.fail(f"input={given!r}; expected=JSON user message; actual={user!r}", pytrace=False)
    return given, system, data


def holders(value, text):
    """Every dict in the JSON payload that has `text` as one of its direct string values."""
    if isinstance(value, dict):
        if text in [child for child in value.values() if isinstance(child, str)]:
            yield value
        for child in value.values():
            yield from holders(child, text)
    elif isinstance(value, list):
        for child in value:
            yield from holders(child, text)


def flag(given, data, text):
    found = list(holders(data, text))
    check((given, data, f"one item object holding {text!r}"), 1, len(found))
    item = found[0]
    check((given, item, "item has a 'truncated' key"), True, "truncated" in item)
    return item.get("truncated")


# Cost counts only uppercase X evidence letters plus a fixed overhead (as in test_summarizer.py).
def x_cost(system, user):
    return 40 + user.count("X")


@pytest.mark.parametrize("mode", ["folder", "entity"])
def test_cut_item_is_flagged_true_and_whole_items_false(mode):
    texts = ("Whole item.", "X" * 120)
    model = FakeModel(context_tokens=256 + 40 + 17, cost=x_cost)
    given, system, data = run(mode, texts, model)
    check((given, data, "cut prefix sent"), True, any(True for _ in holders(data, "X" * 17)))
    whole = flag(given, data, texts[0])
    cut = flag(given, data, "X" * 17)
    check((given, "whole item truncated flag"), False, whole)
    check((given, "cut item truncated flag"), True, cut)
    check((given, "flags are JSON booleans"), (bool, bool), (type(whole), type(cut)))
    check((given, system, "system prompt mentions truncated items"), True, bool(re.search(r"truncat", system, re.I)))
    check((given, system, "system prompt says truncated items are incomplete"), True,
          bool(re.search(r"incomplete|partial|cut (?:off|short)|not (?:the )?(?:whole|full|complete)", system, re.I)))


@pytest.mark.parametrize("mode", ["folder", "entity"])
def test_nothing_cut_means_every_item_flagged_false(mode):
    texts = ("First note text.", "Second note text.", "Third note text.")
    model = FakeModel()
    given, _, data = run(mode, texts, model)
    check((given, data), [False, False, False], [flag(given, data, text) for text in texts])


@pytest.mark.parametrize("mode", ["folder", "entity"])
def test_item_that_exactly_fits_is_not_flagged(mode):
    texts = ("Whole item.", "X" * 17)
    model = FakeModel(context_tokens=256 + 40 + 17, cost=x_cost)
    given, _, data = run(mode, texts, model)
    check((given, data), [False, False], [flag(given, data, text) for text in texts])
