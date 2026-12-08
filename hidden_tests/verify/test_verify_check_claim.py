"""archivist.verify.check_claim: exact citation, single-passage evidence and support_check."""

from __future__ import annotations

from collections import UserList

import pytest
from pydantic import ValidationError

from archivist.types import Location
from archivist.verify import check_claim

from verify_helpers import (
    FILE,
    Spy,
    brief_claims,
    brief_passages,
    claim,
    expect_eq,
    expect_is,
    expect_raises,
    loc,
    passage,
)


def run(c, ps, **kw):
    """check_claim plus a description of the input for messages."""
    desc = f"check_claim(claim={brief_claims([c])[0]!r}, passages={brief_passages(ps)!r}" + (
        f", support_check={kw['support_check'].result!r}-spy)" if "support_check" in kw else ")")
    return check_claim(c, ps, **kw), desc


# ------------------------------------------------------------ basic matching

def test_quote_in_cited_passage_holds():
    c = claim("Grimble gave the party")
    ps = [passage("In the tavern, Grimble gave the party the xyz quest.")]
    got, desc = run(c, ps)
    expect_is(desc, True, got)


def test_quote_not_in_cited_passage_fails():
    c = claim("Grimble gave the dragon")
    ps = [passage("In the tavern, Grimble gave the party the xyz quest.")]
    got, desc = run(c, ps)
    expect_is(desc, False, got)


def test_normalisation_applies_to_quote_and_passage():
    c = claim("“grimble” — THE gnome’s hat", location=loc(page=2))
    ps = [passage('He saw **"Grimble"** - the\u00a0gnome\'s\n`hat`.', location=loc(page=2))]
    got, desc = run(c, ps)
    expect_is(desc, True, got)


def test_empty_location_matches_empty_location():
    c = claim("start of file text", location=Location())
    ps = [passage("Start of file text here.", location=Location())]
    got, desc = run(c, ps)
    expect_is(desc, True, got)


@pytest.mark.parametrize("container", [list, tuple, UserList])
def test_accepts_passage_sequences(container):
    c = claim("Grimble gave the party")
    ps = container([passage("Grimble gave the party a quest.")])
    got, desc = run(c, ps)
    expect_is(desc, True, got)


def test_returns_bool():
    c = claim("Grimble gave the party")
    got, desc = run(c, [passage("Grimble gave the party a quest.")])
    expect_eq(f"type of {desc}", bool, type(got))


# ------------------------------------------------- citation must match exactly

@pytest.mark.parametrize(
    "claim_loc,passage_loc",
    [
        (loc("Tavern"), loc("tavern")),
        (loc("Tavern"), loc("Tavern ")),
        (loc("Tavern"), loc("The Tavern")),
        (loc("Tavern"), Location()),
        (Location(), loc("Tavern")),
        (loc("Tavern"), loc(page=1)),
        (loc(page=1), loc(page=2)),
        (loc(page=1), Location()),
        (loc(timestamp="00:01:00"), loc(timestamp="00:01:01")),
        (loc(timestamp="00:01:00"), loc("00:01:00")),
        (loc("Straße"), loc("Strasse")),
    ],
)
def test_location_must_match_exactly(claim_loc, passage_loc):
    text = "Grimble gave the party the xyz quest."
    c = claim("Grimble gave the party", location=claim_loc)
    ps = [passage(text, location=passage_loc)]
    got, desc = run(c, ps)
    expect_is(desc, False, got)


@pytest.mark.parametrize(
    "passage_file",
    ["campaign/session4.md", "campaign/Session3.md", "session3.md", "campaign/session3.md.md",
     "archive/session3.md", "campaign/sessión3.md", "campaign/ｓession3.md"],
)
def test_file_must_match_exactly(passage_file):
    c = claim("Grimble gave the party", file=FILE)
    ps = [passage("Grimble gave the party the xyz quest.", file=passage_file)]
    got, desc = run(c, ps)
    expect_is(desc, False, got)


@pytest.mark.parametrize("container", [list, tuple])
def test_no_passages_fails(container):
    c = claim("Grimble gave the party")
    got, desc = run(c, container())
    expect_is(desc, False, got)


def test_quote_only_in_uncited_passage_fails():
    c = claim("Grimble gave the party", location=loc("Tavern"))
    ps = [passage("Nothing relevant here at all.", location=loc("Tavern")),
          passage("Grimble gave the party the quest.", location=loc("Road")),
          passage("Grimble gave the party the quest.", file="other.md", location=loc("Tavern"))]
    got, desc = run(c, ps)
    expect_is(desc, False, got)


def test_quote_in_one_of_several_cited_passages_holds():
    c = claim("Grimble gave the party")
    ps = [passage("First chunk, nothing here."), passage("Later Grimble gave the party a quest."),
          passage("Third chunk.", location=loc("Road"))]
    got, desc = run(c, ps)
    expect_is(desc, True, got)


# --------------------------------------------------------- no stitching chunks

@pytest.mark.parametrize(
    "location", [Location(), loc("Gate"), loc(page=7), loc(timestamp="00:01:32")],
    ids=["start", "heading", "page", "timestamp"],
)
def test_cross_chunk_quote_fails_even_when_citations_match(location):
    c = claim("the crown lay beneath the old oak", location=location)
    ps = [passage("Found it: the crown lay", location=location),
          passage("beneath the old oak.", location=location)]
    spy = Spy(True)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, False, got)
    expect_eq(f"support_check calls for {desc}", [], spy.calls)


def test_repeated_chunks_do_not_create_a_quote():
    c = claim("step forward step forward")
    ps = [passage("step forward"), passage("step forward")]
    got, desc = run(c, ps)
    expect_is(desc, False, got)


def test_stitched_quote_is_skipped_but_complete_quote_can_match_later():
    c = claim("the old man said hello")
    raw = "Elsewhere, the **old** man said hello."
    ps = [passage("Then the old"), passage("man said hello."), passage(raw)]
    spy = Spy(True)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, raw)], spy.calls)


# --------------------------------------------------------------- claim format

@pytest.mark.parametrize(
    "text", ["", " \n\t\u00a0", "Grimble offered a quest. The road was muddy.",
             "Was there a quest? The road was muddy.", "Grimble offered a quest! The road was muddy."],
    ids=["empty", "whitespace", "period", "question-mark", "exclamation-mark"],
)
def test_quote_match_does_not_accept_malformed_claim_text(text):
    c = claim("Grimble gave the party", text=text)
    ps = [passage("Grimble gave the party a quest.")]
    got, desc = run(c, ps)
    expect_is(f"{desc}; claim text={text!r}", False, got)


@pytest.mark.parametrize(
    "text", ["Dr. Grimble gave the party a quest.", "J. R. Grimble gave the party a quest.",
             "Grimble gave the party 3.5 coins."],
    ids=["abbreviation", "initials", "decimal"],
)
def test_abbreviations_initials_and_decimals_preserve_single_sentence_claim(text):
    c = claim("Grimble gave the party", text=text)
    ps = [passage(text)]
    got, desc = run(c, ps)
    expect_is(f"{desc}; claim text={text!r}", True, got)


# --------------------------------------------------------------- support_check

def test_support_check_called_once_with_first_matching_raw_cited_passage():
    raw = "  The **old** man\nsaid “hello” — twice.  "
    ps = [passage('The old man said "hello" here too.', location=loc("Road")),
          passage("The old man was silent."), passage(raw, score=0.1),
          passage('The old man said "hello" again.', score=0.9)]
    c = claim('old man said "hello"')
    spy = Spy(True)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, raw)], spy.calls)


def test_rejected_first_matching_passage_falls_back_to_later_raw_match():
    c = claim("Grimble gave the party")
    second = "Grimble gave the party a quest."
    first = f"  {second}  "  # normalizes to the same text, but is distinct raw evidence
    third = "Again, Grimble gave the party a quest."
    ps = [passage(first, score=0.1), passage(second, score=0.9), passage(third)]
    spy = Spy(lambda _, text: text == second)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, first), (c, second)], spy.calls)


def test_all_failing_candidates_are_tried_once_per_distinct_raw_text():
    c = claim("Grimble gave the party")
    first = "Grimble gave the party a riddle."
    second = "Grimble gave the party a hint."
    ps = [passage(first), passage(first, score=0.9), passage(second), passage(first), passage(second)]
    spy = Spy(False)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, False, got)
    expect_eq(f"support_check calls for {desc}", [(c, first), (c, second)], spy.calls)


def test_support_check_false_fails_claim():
    c = claim("Grimble gave the party")
    ps = [passage("Grimble gave the party the quest.")]
    spy = Spy(False)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, False, got)
    expect_eq(f"number of support_check calls for {desc}", 1, len(spy.calls))


def test_support_check_true_keeps_claim():
    c = claim("Grimble gave the party")
    ps = [passage("Grimble gave the party the quest.")]
    spy = Spy(True)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, "Grimble gave the party the quest.")], spy.calls)


@pytest.mark.parametrize(
    "quote,ps",
    [
        ("Grimble gave the dragon", [passage("Grimble gave the party the quest.")]),        # not found
        ("Grimble gave", [passage("Grimble gave the party the quest.")]),                    # 2 words
        ("Grimble gave ... quest", [passage("Grimble gave ... quest")]),                     # ellipsis
        ("Grimble gave the party", [passage("Grimble gave the party.", location=loc("X"))]),  # no cited passage
        ("Grimble gave the party", []),
    ],
)
def test_support_check_not_called_without_quote_match(quote, ps):
    c = claim(quote)
    spy = Spy(True)
    got, desc = run(c, ps, support_check=spy)
    expect_is(desc, False, got)
    expect_eq(f"support_check calls for {desc}", [], spy.calls)


@pytest.mark.parametrize("quote", ["Grimble gave the party", "unmatched quote here"])
def test_non_callable_support_check_raises_even_if_quote_cannot_match(quote):
    c = claim(quote)
    ps = [passage("Grimble gave the party the quest.")]
    expect_raises(lambda: check_claim(c, ps, support_check=False),
                  f"check_claim({c!r}, {ps!r}, support_check=False)", (TypeError, ValidationError))


def test_support_check_is_keyword_only():
    c = claim("Grimble gave the party")
    ps = [passage("Grimble gave the party the quest.")]
    expect_raises(lambda: check_claim(c, ps, Spy(True)),
                  "check_claim(claim, passages, spy)  # support_check passed positionally", (TypeError,))


# ------------------------------------------------------------- purity, types

def test_inputs_not_mutated():
    c = claim("the old man said hello")
    ps = [passage("Then the old"), passage("x", location=loc("Road")), passage("man said hello.")]
    ps_copy = list(ps)
    dumps = [p.model_dump() for p in ps]
    cdump = c.model_dump()
    check_claim(c, ps, support_check=Spy(True))
    expect_eq("passages list after check_claim", ps_copy, ps)
    expect_eq("passage dumps after check_claim", dumps, [p.model_dump() for p in ps])
    expect_eq("claim dump after check_claim", cdump, c.model_dump())


@pytest.mark.parametrize(
    "bad_claim,bad_passages",
    [
        ("Grimble gave the party", [passage("Grimble gave the party.")]),
        ({"text": "t", "quote": "Grimble gave the party",
          "source": {"file": FILE, "location": {"heading": "Tavern"}}}, [passage("Grimble gave the party.")]),
        (None, [passage("Grimble gave the party.")]),
        (claim("Grimble gave the party"), ["Grimble gave the party."]),
        (claim("Grimble gave the party"), [{"file": FILE, "location": {"heading": "Tavern"},
                                            "text": "Grimble gave the party.", "score": 1.0}]),
        (claim("Grimble gave the party"), None),
        (claim("Grimble gave the party"), 5),
    ],
)
def test_wrong_argument_types_raise(bad_claim, bad_passages):
    expect_raises(lambda: check_claim(bad_claim, bad_passages),
                  f"check_claim({bad_claim!r}, {bad_passages!r})", (TypeError, ValidationError))
