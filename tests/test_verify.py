"""Tests for archivist.verify (docs/contracts/verify.md)."""

from __future__ import annotations

import time

import pydantic
import pytest

from archivist.types import (
    Answer,
    Citation,
    Claim,
    DraftAnswer,
    Location,
    Passage,
)
from archivist.verify import check_claim, normalize, quote_matches, verify

TAVERN = Location(heading="Tavern")
ROAD = Location(heading="Road")


def passage(text, file="s3.md", loc=TAVERN, score=1.0):
    return Passage(file=file, location=loc, text=text, score=score)


def claim(quote, file="s3.md", loc=TAVERN, text="A claim."):
    return Claim(text=text, quote=quote, source=Citation(file=file, location=loc))


PASSAGES = (
    passage("The innkeeper Grimble gave the party the xyz quest."),
    passage("They left at dawn on the north road.", loc=ROAD),
    passage("Grimble died in session 8.", file="s8.md", loc=Location()),
)


# --- normalize --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello  World", "hello world"),
        ("  lead\n\ttrail \u00a0", "lead trail"),
        ("\u2018a\u2019 \u201ab\u201b \u2032c", "'a' 'b' 'c"),
        ("\u201ca\u201d \u201eb\u201f \u2033c\u2033 \u00abd\u00bb", '"a" "b" "c" "d"'),
        ("a\u2010b\u2011c\u2012d\u2013e\u2014f\u2015g\u2212h", "a-b-c-d-e-f-g-h"),
        ("**bold** _it_ `code` __x__ ***both*** ___also___", "bold it code x both also"),
        ("(**bold**) **a _nested_ word**", "(bold) a nested word"),
        ("*alpha **beta*** gamma", "alpha beta gamma"),
        ("***alpha** beta* gamma", "alpha beta gamma"),
        ("**alpha *beta*** gamma", "alpha beta gamma"),
        ("_alpha __beta___ gamma", "alpha beta gamma"),
        ("`f_ile *x*` snake_case_word", "f_ile *x* snake_case_word"),
        ("_**alpha beta**_ gamma", "alpha beta gamma"),
        ("__alpha ___f_ile_____ gamma", "alpha f_ile gamma"),
        ("***alpha** beta", "*alpha beta"),
        ("a_**bold**_z", "a_**bold**_z"),
        ("f_ile a*b*c pre`fix`ed a__b__c", "f_ile a*b*c pre`fix`ed a__b__c"),
        ("left * _ ` right", "left * _ ` right"),
        ("* spaced* _spaced _ ` code` `code `", "* spaced* _spaced _ ` code` `code `"),
        ("`` literal ``", "`` literal ``"),
        ("`` a `b` **c** _d_ ``", "`` a `b` **c** _d_ ``"),
        ("``a `b` **c** _d_``", "a `b` **c** _d_"),
        ("`a``", "`a``"),
        ("\ufb01ne", "fine"),  # NFKC ligature
        ("Stra\u00dfe", "strasse"),  # casefold
        ("\uff21\uff22\uff23", "abc"),  # fullwidth
        ("line1\r\nline2\u2028line3", "line1 line2 line3"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_idempotent():
    for s in ["“Grimble’s” — **quest**", "\u2033x\u2033", "\u01f0 \u212b"]:
        assert normalize(normalize(s)) == normalize(s)


def test_normalize_type_error():
    with pytest.raises(TypeError):
        normalize(None)  # type: ignore[arg-type]


# --- quote_matches ----------------------------------------------------------


@pytest.mark.parametrize(
    ("quote", "text", "expected"),
    [
        ("gave the party", "Grimble gave the party the quest.", True),
        ("GAVE  the\nparty", "Grimble gave the party the quest.", True),
        ("Grimble\u2019s old inn", "We met at Grimble's *old* inn today.", True),
        ("the north-road gate", "by the north\u2014road gate", True),
        ("gave the", "Grimble gave the party", False),  # only 2 words
        ("gave the party...", "Grimble gave the party...", False),  # ellipsis
        ("gave \u2026 the party", "gave \u2026 the party", False),
        ("gave a party", "Grimble gave the party", False),
        ("", "anything at all here", False),
        ("a b c", "a b c", True),
        ("a ٢ z", "a ٢ z", True),
        ("a b !", "a b !", False),
        ("a _ 3", "a _ 3", False),
        (". !!! ?", ". !!! ?", False),
        ("gave the party\ufe19", "gave the party...", False),  # vertical ellipsis
        ("gave the party\uff0e\uff0e\uff0e", "gave the party...", False),
        ("gave the party", "forgave the party", False),
        ("gave the party", "gave the partygoers", False),
        ("gave the party", "x_gave the party", False),
        ("gave the party", "gave the party_2", False),
        ("gave the party", "q\u0301gave the party", False),
        ("saw a q", "saw a q\u0301", False),
        ("gave the party", "forgave the party; later, (gave the party).", True),
        ('"gave the party"', 'x"gave the party"y', True),
        ("the file name", "the f_ile name", False),
        ("the f_ile name", "the **f_ile** name", True),
        ("alpha f_ile gamma", "*alpha **f_ile*** gamma", True),
        ("the literal code", "the `**literal**` code", False),
        ("alpha beta gamma", "*alpha **beta*** gamma", True),
        ("alpha beta gamma", "`` alpha `beta` gamma ``", False),
    ],
)
def test_quote_matches(quote, text, expected):
    assert quote_matches(quote, text) is expected


def test_quote_matches_type_error():
    with pytest.raises(TypeError):
        quote_matches(b"a b c", "a b c")  # type: ignore[arg-type]


# --- check_claim ------------------------------------------------------------


def test_check_claim_match():
    assert check_claim(claim("gave the party the xyz quest"), PASSAGES) is True


def test_check_claim_wrong_location_or_file():
    assert check_claim(claim("gave the party", loc=ROAD), PASSAGES) is False
    assert check_claim(claim("gave the party", file="s8.md"), PASSAGES) is False
    assert check_claim(claim("gave the party", loc=Location()), PASSAGES) is False


def test_check_claim_no_passages():
    assert check_claim(claim("gave the party"), ()) is False
    assert check_claim(claim("gave the party"), []) is False


def test_check_claim_does_not_join_chunks_at_the_same_citation():
    parts = (
        passage("the party took"),
        passage("the quest gladly"),
        passage("party took the quest", loc=ROAD),
    )
    calls = []

    def support(c, raw):
        calls.append((c, raw))
        return True

    assert check_claim(claim("party took the quest"), parts, support_check=support) is False
    assert calls == []
    assert check_claim(claim("the quest gladly"), parts) is True


@pytest.mark.parametrize("supporting_index", [0, 1, None])
def test_check_claim_checks_distinct_raw_passages_until_supported(supporting_index):
    c = claim("gave the party")
    raw = ("  Grimble GAVE\n **the party** a key.  ", "Grimble gave the party a key.")
    parts = (
        passage("Grimble forgave the party."),  # clipped quote, not a match
        passage("He gave the party a gift.", loc=ROAD),  # wrong citation
        passage(raw[0]),
        passage(raw[0]),  # exact duplicate must not call support again
        passage(raw[1]),
    )
    calls = []

    def support(claim_arg, passage_arg):
        calls.append((claim_arg, passage_arg))
        return supporting_index is not None and passage_arg == raw[supporting_index]

    assert check_claim(c, parts, support_check=support) is (supporting_index is not None)
    expected = raw[:1] if supporting_index == 0 else raw
    assert calls == [(c, text) for text in expected]


def test_check_claim_support_check():
    calls = []

    def yes(c, text):
        calls.append((c, text))
        return True

    c = claim("gave the party the xyz quest")
    assert check_claim(c, PASSAGES, support_check=yes) is True
    assert calls == [(c, PASSAGES[0].text)]
    assert check_claim(c, PASSAGES, support_check=lambda c, t: False) is False

    calls.clear()
    assert check_claim(claim("not in passage text"), PASSAGES, support_check=yes) is False
    assert calls == []  # only called after the quote matched


@pytest.mark.parametrize(
    "text",
    [
        "Dr. A. B. Grimble gave the quest.",
        "J. R. R. Tolkien gave the quest.",
        "The reward was 3.5 gold.",
        "Mr. J. Smith, Jr. walked 3.5 km to the U.S. border.",
        "The reward was 3.14 gold, i.e. a small sum.",
        "At 9 a.m. Grimble gave the quest.",
        "The Ph.D. candidate gave the quest... and then left.",
        "Grimble gave the quest",
    ],
)
def test_check_claim_accepts_one_sentence_with_internal_periods(text):
    assert check_claim(claim("gave the party", text=text), PASSAGES) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \n\u00a0",
        "Grimble gave the quest. The party left.",
        '"Grimble gave the quest!" The party left.',
        "Did Grimble give the quest? Yes.",
        "Grimble gave the quest.\nThe party left.",
        "**Grimble gave the quest.** **The party left.**",
        "任务开始了。队伍出发了。",
    ],
)
def test_check_claim_rejects_blank_and_clear_multiple_sentences(text):
    invalid = claim("gave the party", text=text)
    calls = []

    def support(c, raw):
        calls.append((c, raw))
        return True

    assert check_claim(invalid, PASSAGES) is False
    assert check_claim(invalid, PASSAGES, support_check=support) is False
    assert calls == []


def test_check_claim_type_errors():
    c = claim("gave the party")
    with pytest.raises(TypeError):
        check_claim("not a claim", PASSAGES)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_claim(c, "text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_claim(c, [{"file": "s3.md"}])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        check_claim(c, PASSAGES, support_check=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_claim(c, PASSAGES, support_check=lambda c, t: "yes")


# --- verify -----------------------------------------------------------------

GOOD1 = claim("gave the party the xyz quest", text="Grimble gave the quest.")
GOOD2 = claim("left at dawn", loc=ROAD, text="They left at dawn.")
BAD = claim("Grimble is alive and well", text="Grimble lives.")


def test_verify_all_hold():
    draft = DraftAnswer(summary="Grimble cursed the party.", claims=(GOOD1, GOOD2))
    result = verify(draft, PASSAGES, closest_note="s8.md")
    assert result == Answer(
        summary=GOOD1.text, claims=(GOOD1, GOOD2), status="verified", closest_note=None
    )


def test_verify_partial():
    draft = DraftAnswer(summary="Grimble.", claims=(BAD, GOOD2, GOOD1))
    result = verify(draft, PASSAGES, closest_note="s8.md")
    assert result == Answer(
        summary="They left at dawn.", claims=(GOOD2, GOOD1), status="partial"
    )


def test_verify_cannot_open_with_a_multi_sentence_claim():
    invalid = claim("gave the party", text="Grimble gave the quest. The party accepted.")
    draft = DraftAnswer(summary=invalid.text, claims=(invalid, GOOD2))
    assert verify(draft, PASSAGES) == Answer(
        summary=GOOD2.text, claims=(GOOD2,), status="partial"
    )


def test_verify_none_hold():
    draft = DraftAnswer(summary="Grimble.", claims=(BAD,))
    assert verify(draft, PASSAGES) == Answer(summary="", claims=(), status="not_found")
    assert verify(draft, PASSAGES, closest_note="s8.md") == Answer(
        summary="", claims=(), status="not_found", closest_note="s8.md"
    )


def test_verify_no_claims():
    draft = DraftAnswer(summary="", claims=())
    assert verify(draft, PASSAGES, closest_note="a.md").status == "not_found"
    assert verify(draft, (), closest_note="a.md").closest_note == "a.md"


def test_verify_support_check_rejection_makes_partial():
    draft = DraftAnswer(summary="S.", claims=(GOOD1, GOOD2))
    result = verify(draft, PASSAGES, support_check=lambda c, t: c is not GOOD1)
    assert result == Answer(summary=GOOD2.text, claims=(GOOD2,), status="partial")


def test_verify_does_not_mutate_inputs():
    passages = list(PASSAGES)
    draft = DraftAnswer(summary="S.", claims=(BAD, GOOD1))
    before = (passages.copy(), draft.model_copy())
    verify(draft, passages)
    assert (passages, draft) == before


def test_verify_type_errors():
    draft = DraftAnswer(summary="S.", claims=(GOOD1,))
    with pytest.raises(TypeError):
        verify({"summary": "S.", "claims": ()}, PASSAGES)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify(draft, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify(draft, PASSAGES, closest_note=3)  # type: ignore[arg-type]
    with pytest.raises((TypeError, pydantic.ValidationError)):
        verify(DraftAnswer(summary="", claims=()), PASSAGES, closest_note="/abs.md")


def test_verify_speed():
    words = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do".split()
    passages = []
    claims = []
    for i in range(50):
        body = " ".join(words[(i + j) % len(words)] for j in range(330))
        text = f"passage{i} {body}"[:2000]
        loc = Location(page=i + 1)
        passages.append(passage(text, loc=loc))
        claims.append(claim(" ".join(text.split()[5:12]), loc=loc))
    draft = DraftAnswer(summary="S.", claims=tuple(claims))
    verify(draft, passages)  # warm-up
    start = time.perf_counter()
    result = verify(draft, passages)
    elapsed = time.perf_counter() - start
    assert result.status == "verified"
    assert elapsed < 0.05, f"verify took {elapsed * 1000:.1f} ms"
