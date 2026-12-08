"""archivist.verify.verify: verified / partial / not_found mapping (D38, D40, S-19, P-69, P-70)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from archivist.types import Answer, DraftAnswer
from archivist.verify import verify

from verify_helpers import (
    Spy,
    brief_claims,
    brief_passages,
    claim,
    draft,
    expect_eq,
    expect_raises,
    loc,
    passage,
)

NOTE = "campaign/npcs.md"

PASSAGES = [
    passage("In the tavern, Grimble gave the party the xyz quest.", location=loc("Tavern")),
    passage("The road north was **muddy** and long.", location=loc("Road")),
    passage("The crown lay beneath the old oak.", file="maps/forest.pdf.md", location=loc(page=3)),
    passage("[00:01:05] Grimble laughed at the bard’s song.", file="audio/s3.m4a.md",
            location=loc(timestamp="00:01:05")),
]

OK1 = claim("Grimble gave the party", text="Grimble gave the quest.", location=loc("Tavern"))
OK2 = claim("road north was muddy", text="The road was muddy.", location=loc("Road"))
OK3 = claim("crown lay beneath", text="The crown is under the oak.", file="maps/forest.pdf.md",
            location=loc(page=3))
OK4 = claim("Grimble laughed at the bard's song", text="Grimble laughed.", file="audio/s3.m4a.md",
            location=loc(timestamp="00:01:05"))
BAD_QUOTE = claim("Grimble gave the dragon", text="Grimble gave the dragon a quest.", location=loc("Tavern"))
BAD_LOC = claim("Grimble gave the party", text="Wrong heading.", location=loc("Road"))
BAD_FILE = claim("Grimble gave the party", text="Wrong file.", file="campaign/session4.md",
                 location=loc("Tavern"))
BAD_ELLIPSIS = claim("Grimble gave ... quest", text="Ellipsis.", location=loc("Tavern"))
BAD_SHORT = claim("Grimble gave", text="Two words.", location=loc("Tavern"))


def run(d: DraftAnswer, ps, **kw):
    desc = (f"verify(draft=(summary={d.summary!r}, claims={brief_claims(d.claims)!r}), "
            f"passages={brief_passages(ps)!r}, "
            + ", ".join(f"{k}={(v.result if isinstance(v, Spy) else v)!r}" for k, v in kw.items()) + ")")
    return verify(d, ps, **kw), desc


def answer(status, summary, claims, closest_note=None) -> Answer:
    return Answer(summary=summary, claims=tuple(claims), status=status, closest_note=closest_note)


# ------------------------------------------------------------------ verified

def test_all_claims_hold_is_verified_with_first_claim_in_draft_order_as_summary():
    # Passage order does not select the lead; claim order does.
    d = draft("The dragon gave the quest.", OK3, OK2, OK1, OK4)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("verified", OK3.text, [OK3, OK2, OK1, OK4]), got)


def test_verified_ignores_closest_note():
    d = draft("Grimble gave the quest.", OK1)
    got, desc = run(d, PASSAGES, closest_note=NOTE)
    expect_eq(desc, answer("verified", "Grimble gave the quest.", [OK1], None), got)


def test_verified_summary_is_cited_claim_text_verbatim_not_draft_or_quote():
    text = "**Grimble** — the gnome — gave „the“ quest ✓."
    c = claim(OK1.quote, text=text, location=loc("Tavern"))
    d = draft("An uncited opening sentence.", c)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("verified", text, [c]), got)


def test_verified_with_empty_draft_summary_uses_first_claim_text():
    d = draft("", OK1, OK2)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("verified", OK1.text, [OK1, OK2]), got)


def test_result_type_and_tuple_claims():
    d = draft("s", OK1)
    got, desc = run(d, PASSAGES)
    expect_eq(f"type of {desc}", Answer, type(got))
    expect_eq(f"type of claims of {desc}", tuple, type(got.claims))


# -------------------------------------------------------------------- partial

def test_some_hold_is_partial_with_first_holding_claim_as_summary():
    d = draft("Draft summary.", BAD_QUOTE, OK2, BAD_LOC, OK1, OK3)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("partial", OK2.text, [OK2, OK1, OK3]), got)


def test_partial_when_first_claim_holds():
    d = draft("Draft summary.", OK3, BAD_FILE, OK4)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("partial", OK3.text, [OK3, OK4]), got)


def test_partial_ignores_closest_note():
    d = draft("Draft summary.", OK1, BAD_QUOTE)
    got, desc = run(d, PASSAGES, closest_note=NOTE)
    expect_eq(desc, answer("partial", OK1.text, [OK1], None), got)


def test_partial_summary_is_claim_text_verbatim():
    c = claim("Grimble gave the party", text="„Grimble“ — the **gnome** — gave it ✓", location=loc("Tavern"))
    d = draft("Draft.", BAD_SHORT, c)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("partial", "„Grimble“ — the **gnome** — gave it ✓", [c]), got)


@pytest.mark.parametrize("bad", [BAD_QUOTE, BAD_LOC, BAD_FILE, BAD_ELLIPSIS, BAD_SHORT],
                         ids=["quote", "location", "file", "ellipsis", "two-words"])
def test_each_failure_kind_drops_claim(bad):
    d = draft("Draft.", OK1, bad, OK2)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("partial", OK1.text, [OK1, OK2]), got)


def test_claim_order_preserved_with_many_claims():
    ps = [passage(f"Passage number {i} says token{i} is here.", location=loc(f"H{i}")) for i in range(12)]
    claims = []
    for i in range(12):
        if i % 3 == 1:
            claims.append(claim(f"says token{i} is missing", text=f"fail {i}", location=loc(f"H{i}")))
        else:
            claims.append(claim(f"says token{i} is here", text=f"ok {i}", location=loc(f"H{i}")))
    d = draft("Draft.", *claims)
    expected_claims = [c for i, c in enumerate(claims) if i % 3 != 1]
    got, desc = run(d, ps)
    expect_eq(desc, answer("partial", "ok 0", expected_claims), got)


def test_duplicate_claims_kept_in_order():
    d = draft("Draft.", OK1, BAD_QUOTE, OK1)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("partial", OK1.text, [OK1, OK1]), got)


def test_cross_chunk_claim_is_dropped_and_cannot_supply_summary():
    ps = [passage("Then the old", location=loc("Gate")), PASSAGES[0],
          passage("man said hello to us.", location=loc("Gate"))]
    span = claim("the old man said hello", text="The old man greeted us.", location=loc("Gate"))
    d = draft(span.text, span, OK1)
    got, desc = run(d, ps)
    expect_eq(desc, answer("partial", OK1.text, [OK1]), got)


# ------------------------------------------------------------------ not_found

def test_no_claim_holds_is_not_found_with_closest_note():
    d = draft("Draft summary.", BAD_QUOTE, BAD_LOC, BAD_FILE)
    got, desc = run(d, PASSAGES, closest_note=NOTE)
    expect_eq(desc, answer("not_found", "", [], NOTE), got)


def test_no_claim_holds_without_closest_note():
    d = draft("Draft summary.", BAD_QUOTE)
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("not_found", "", [], None), got)


def test_new_passage_text_for_same_citation_does_not_reuse_stale_verdict():
    d = draft("Draft.", OK1)
    before = [PASSAGES[0]]
    after = [passage("Nobody offered a quest.", location=loc("Tavern"))]
    got, desc = run(d, before)
    expect_eq(desc, answer("verified", OK1.text, [OK1]), got)
    got, desc = run(d, after)
    expect_eq(desc, answer("not_found", "", []), got)


def test_no_claim_holds_with_explicit_none_closest_note():
    d = draft("Draft summary.", BAD_QUOTE)
    got, desc = run(d, PASSAGES, closest_note=None)
    expect_eq(desc, answer("not_found", "", [], None), got)


def test_zero_claim_draft_is_not_found():
    d = draft("The model claims something.")
    got, desc = run(d, PASSAGES, closest_note=NOTE)
    expect_eq(desc, answer("not_found", "", [], NOTE), got)


def test_zero_claim_draft_without_closest_note():
    d = draft("")
    got, desc = run(d, PASSAGES)
    expect_eq(desc, answer("not_found", "", [], None), got)


@pytest.mark.parametrize("container", [list, tuple])
def test_no_passages_is_not_found(container):
    d = draft("Draft summary.", OK1, OK2)
    got, desc = run(d, container(), closest_note=NOTE)
    expect_eq(desc, answer("not_found", "", [], NOTE), got)


def test_closest_note_non_ascii_kept_verbatim():
    note = "Notizen/Ärger über Grimble.md"
    d = draft("x", BAD_QUOTE)
    got, desc = run(d, PASSAGES, closest_note=note)
    expect_eq(desc, answer("not_found", "", [], note), got)


# -------------------------------------------------------------- support_check

def test_support_check_rejection_of_first_claim_changes_summary():
    spy = Spy(lambda c, _: c != OK2)
    d = draft(OK2.text, OK2, OK1, OK3)
    got, desc = run(d, PASSAGES, support_check=spy)
    expect_eq(desc + " [support_check rejects OK2]", answer("partial", OK1.text, [OK1, OK3]), got)


def test_support_check_false_for_all_gives_not_found():
    spy = Spy(False)
    d = draft("Draft.", OK1, OK2)
    got, desc = run(d, PASSAGES, support_check=spy, closest_note=NOTE)
    expect_eq(desc, answer("not_found", "", [], NOTE), got)


def test_support_check_true_for_all_gives_verified():
    spy = Spy(True)
    d = draft("Draft.", OK1, OK2, OK3, OK4)
    got, desc = run(d, PASSAGES, support_check=spy)
    expect_eq(desc, answer("verified", OK1.text, [OK1, OK2, OK3, OK4]), got)


def test_support_check_called_only_for_quote_matches_in_claim_order():
    spy = Spy(True)
    d = draft("Draft.", BAD_QUOTE, OK2, BAD_LOC, OK1, BAD_ELLIPSIS, OK4, BAD_SHORT)
    road_nonmatch = passage("The path was dry here.", location=loc("Road"))
    road_later_match = passage("The road north was muddy elsewhere too.", location=loc("Road"))
    got, desc = run(d, [road_nonmatch, *PASSAGES, road_later_match], support_check=spy)
    expect_eq(desc, answer("partial", OK2.text, [OK2, OK1, OK4]), got)
    expect_eq(f"support_check calls for {desc}",
              [(OK2, PASSAGES[1].text), (OK1, PASSAGES[0].text), (OK4, PASSAGES[3].text)], spy.calls)


@pytest.mark.parametrize("claims", [(), (BAD_QUOTE,), (OK1,)], ids=["no-claims", "no-match", "match"])
def test_non_callable_support_check_raises(claims):
    d = draft("Draft.", *claims)
    expect_raises(lambda: verify(d, PASSAGES, support_check=False),
                  f"verify({d!r}, {PASSAGES!r}, support_check=False)", (TypeError, ValidationError))


def test_support_check_not_called_for_zero_claims():
    spy = Spy(True)
    d = draft("Draft.")
    got, desc = run(d, PASSAGES, support_check=spy)
    expect_eq(desc, answer("not_found", "", []), got)
    expect_eq(f"support_check calls in {desc}", [], spy.calls)


# ---------------------------------------------------------------- non-ASCII

def test_non_ascii_claims():
    ps = [
        passage("Er sagte: „Die Straße ist lang und **steinig**“.", file="notizen/reise.md",
                location=loc("Überschrift")),
        passage("Москва — столица России.", file="заметки/город.md", location=loc(page=2)),
        passage("Καλημέρα κόσμε, φίλε μου.", file="σημειώσεις.md", location=loc(timestamp="00:00:09")),
        passage("東京は日本の首都です。 大きな 都市 です", file="ノート.md", location=loc("東京")),
    ]
    c_de = claim('die STRASSE ist lang und steinig', text="Die Straße ist lang.",
                 file="notizen/reise.md", location=loc("Überschrift"))
    c_ru = claim("МОСКВА - столица России", text="Москва — столица.", file="заметки/город.md",
                 location=loc(page=2))
    c_el = claim("καλημέρα κόσμε, φίλε", text="Χαιρετισμός.", file="σημειώσεις.md",
                 location=loc(timestamp="00:00:09"))
    c_ja = claim("大きな 都市 です", text="東京は大きい。", file="ノート.md", location=loc("東京"))
    d = draft("Antwort: „Ja“ — Да — Ναι — はい.", c_de, c_ru, c_el, c_ja)
    got, desc = run(d, ps)
    expect_eq(desc, answer("verified", c_de.text, [c_de, c_ru, c_el, c_ja]), got)


def test_non_ascii_location_must_match_exactly():
    ps = [passage("Die Straße ist lang.", file="notizen/reise.md", location=loc("Überschrift"))]
    c = claim("die straße ist", file="notizen/reise.md", location=loc("Uberschrift"))
    d = draft("x", c)
    got, desc = run(d, ps, closest_note="notizen/reise.md")
    expect_eq(desc, answer("not_found", "", [], "notizen/reise.md"), got)


# ------------------------------------------------------------- purity, types

def test_inputs_not_mutated():
    d = draft("Draft.", BAD_QUOTE, OK2, OK1)
    ps = list(PASSAGES)
    ps_copy = list(ps)
    d_dump = d.model_dump()
    p_dumps = [p.model_dump() for p in ps]
    verify(d, ps, support_check=Spy(True), closest_note=NOTE)
    expect_eq("passages list after verify", ps_copy, ps)
    expect_eq("passage dumps after verify", p_dumps, [p.model_dump() for p in ps])
    expect_eq("draft dump after verify", d_dump, d.model_dump())


def test_repeated_calls_give_equal_results():
    d = draft("Draft.", BAD_QUOTE, OK2, OK1)
    first, desc = run(d, PASSAGES, closest_note=NOTE)
    second, _ = run(d, PASSAGES, closest_note=NOTE)
    expect_eq(f"second call of {desc}", first, second)


def test_keyword_only_arguments():
    d = draft("Draft.", OK1)
    expect_raises(lambda: verify(d, PASSAGES, Spy(True)),
                  "verify(draft, passages, spy)  # support_check passed positionally", (TypeError,))
    expect_raises(lambda: verify(d, PASSAGES, None, NOTE),
                  "verify(draft, passages, None, note)  # closest_note passed positionally", (TypeError,))


@pytest.mark.parametrize(
    "bad_draft,bad_passages",
    [
        ("Grimble gave the quest.", PASSAGES),
        ({"summary": "s", "claims": ()}, PASSAGES),
        (None, PASSAGES),
        (Answer(summary="s", claims=(OK1,), status="verified"), PASSAGES),
        (draft("s", OK1), ["In the tavern, Grimble gave the party the xyz quest."]),
        (draft("s", OK1), None),
        (draft("s", OK1), 3),
    ],
)
def test_wrong_argument_types_raise(bad_draft, bad_passages):
    expect_raises(lambda: verify(bad_draft, bad_passages), f"verify({bad_draft!r}, {bad_passages!r})",
                  (TypeError, ValidationError))


def test_wrong_closest_note_type_raises():
    d = draft("Draft.")
    expect_raises(lambda: verify(d, PASSAGES, closest_note=5), "verify(zero-claim draft, passages, closest_note=5)",
                  (TypeError, ValidationError))
