"""archivist.verify, round 3: latest contract items (docs/contracts/verify.md).

- nested paired Markdown emphasis normalises without erasing intrinsic word characters;
- literal in-word markers and code-span contents are preserved;
- support_check is tried on distinct matching same-citation passages, in order, until one is True;
- blank and clearly multi-sentence claim text is rejected; abbreviations, initials, decimals tolerated;
- summary equals the text of the first holding claim.
"""

from __future__ import annotations

import pytest

from archivist.types import Answer
from archivist.verify import check_claim, normalize, quote_matches, verify

from verify_helpers import (
    Spy,
    brief_claims,
    brief_passages,
    claim,
    draft,
    expect_eq,
    expect_is,
    loc,
    passage,
)


def run_check(c, ps, **kw):
    desc = f"check_claim(claim={brief_claims([c])[0]!r}, text={c.text!r}, passages={brief_passages(ps)!r}" + (
        f", support_check={kw['support_check'].result!r}-spy)" if "support_check" in kw else ")")
    return check_claim(c, ps, **kw), desc


def run_verify(d, ps, **kw):
    desc = (f"verify(draft=(summary={d.summary!r}, claims={[(c.text, *t) for c, t in zip(d.claims, brief_claims(d.claims))]!r}), "
            f"passages={brief_passages(ps)!r}, "
            + ", ".join(f"{k}={(v.result if isinstance(v, Spy) else v)!r}" for k, v in kw.items()) + ")")
    return verify(d, ps, **kw), desc


def answer(status, summary, claims, closest_note=None) -> Answer:
    return Answer(summary=summary, claims=tuple(claims), status=status, closest_note=closest_note)


# ============================================================ nested emphasis

NESTED_CASES = [
    ("*alpha **beta*** gamma", "alpha beta gamma"),          # the contract example
    ("***alpha** beta* gamma", "alpha beta gamma"),          # strong opening inside em
    ("**alpha *beta* gamma**", "alpha beta gamma"),          # em inside strong
    ("*alpha **beta** gamma*", "alpha beta gamma"),          # strong inside em
    ("__alpha _beta_ gamma__", "alpha beta gamma"),          # underscore variants
    ("_alpha __beta___ gamma", "alpha beta gamma"),
    ("**bold _mixed_ text**", "bold mixed text"),            # mixed marker kinds
    ("_alpha **beta** gamma_", "alpha beta gamma"),
    ("***alpha*** **beta *gamma***", "alpha beta gamma"),
    ("(*alpha **beta***), gamma!", "(alpha beta), gamma!"),  # surrounding punctuation kept
    ("**Alpha *BETA*** Gamma", "alpha beta gamma"),          # casefold still applies
]


@pytest.mark.parametrize("text,expected", NESTED_CASES)
def test_nested_emphasis_normalises(text, expected):
    expect_eq(f"normalize({text!r})", expected, normalize(text))


@pytest.mark.parametrize("text,expected", NESTED_CASES)
def test_nested_emphasis_quote_matches_plain(text, expected):
    expect_is(f"quote_matches({expected!r}, {text!r})", True, quote_matches(expected, text))
    expect_is(f"quote_matches({text!r}, {expected!r})", True, quote_matches(text, expected))


def test_nested_emphasis_in_cited_passage_holds():
    raw = "Then *alpha **beta*** gamma happened."
    c = claim("alpha beta gamma", text="Alpha beta gamma happened.")
    got, desc = run_check(c, [passage(raw)])
    expect_is(desc, True, got)


# ====================================== intrinsic word characters preserved

LITERAL_CASES = [
    # identifiers with in-word markers, bare or wrapped in emphasis
    ("f_ile", "f_ile"),
    ("snake_case_name", "snake_case_name"),
    ("**f_ile**", "f_ile"),
    ("*snake_case_name*", "snake_case_name"),
    ("_snake_case_", "snake_case"),
    ("*alpha **f_ile*** gamma", "alpha f_ile gamma"),
    ("**use f_ile and x_y_z now**", "use f_ile and x_y_z now"),
    ("2*3*4", "2*3*4"),
    ("a**b**c", "a**b**c"),
    ("x__y__z", "x__y__z"),
    ("*alpha a*b beta*", "alpha a*b beta"),
    # code-span contents preserved verbatim (apart from casefold/whitespace rules)
    ("`*x*`", "*x*"),
    ("`__init__`", "__init__"),
    ("`**a** _b_`", "**a** _b_"),
    ("call `__init__` now", "call __init__ now"),
    ("*call `f_ile` now*", "call f_ile now"),
    ("**see `*alpha **beta***`**", "see *alpha **beta***"),
    ("``a ` *b*``", "a ` *b*"),
]


@pytest.mark.parametrize("text,expected", LITERAL_CASES)
def test_literal_markers_and_code_contents_preserved(text, expected):
    expect_eq(f"normalize({text!r})", expected, normalize(text))


@pytest.mark.parametrize(
    "quote,text",
    [
        ("alpha beta gamma", "alpha be*ta gamma"),          # in-word marker is not erased
        ("alpha beta gamma", "alpha be_ta gamma"),
        ("alpha beta gamma", "alpha `*beta*` gamma"),       # code content is not de-emphasised
        ("call init now", "call `__init__` now"),
        ("use file here", "**use f_ile here**"),
    ],
)
def test_literal_markers_not_stripped_for_matching(quote, text):
    expect_is(f"quote_matches({quote!r}, {text!r})", False, quote_matches(quote, text))


@pytest.mark.parametrize(
    "quote,text",
    [
        ("call `__init__` now", "Please call ``__init__`` now."),
        ("use f_ile here", "**use f_ile here**"),
        ("alpha `*beta*` gamma", "Then alpha ``*beta*`` gamma."),
    ],
)
def test_literal_markers_kept_for_matching(quote, text):
    expect_is(f"quote_matches({quote!r}, {text!r})", True, quote_matches(quote, text))


# ================================================ support_check passage order

QUOTE = "Grimble gave the party"


def test_false_then_true_later_passage_holds_and_stops():
    p1 = "Grimble gave the party a riddle."
    p2 = "Grimble gave the party a quest."
    p3 = "Again, Grimble gave the party a map."
    ps = [passage(p1), passage(p2), passage(p3)]
    c = claim(QUOTE)
    spy = Spy(lambda _, t: t == p2)
    got, desc = run_check(c, ps, support_check=spy)
    expect_is(desc + " [support_check True only for 2nd]", True, got)
    expect_eq(f"support_check calls for {desc}", [(c, p1), (c, p2)], spy.calls)


def test_several_false_then_true_on_last():
    texts = [f"Grimble gave the party item {i}." for i in range(5)]
    ps = [passage(t) for t in texts]
    c = claim(QUOTE)
    spy = Spy(lambda _, t: t == texts[-1])
    got, desc = run_check(c, ps, support_check=spy)
    expect_is(desc + " [support_check True only for last]", True, got)
    expect_eq(f"support_check calls for {desc}", [(c, t) for t in texts], spy.calls)


def test_first_true_stops_without_checking_later_passages():
    p1 = "Grimble gave the party a quest."
    p2 = "Later, Grimble gave the party a map."
    c = claim(QUOTE)
    spy = Spy(True)
    got, desc = run_check(c, [passage(p1), passage(p2)], support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, p1)], spy.calls)


def test_order_is_passage_order_not_score():
    low = "Grimble gave the party a quest (low score)."
    high = "Grimble gave the party a quest (high score)."
    c = claim(QUOTE)
    spy = Spy(False)
    got, desc = run_check(c, [passage(low, score=0.01), passage(high, score=99.0)], support_check=spy)
    expect_is(desc, False, got)
    expect_eq(f"support_check calls for {desc}", [(c, low), (c, high)], spy.calls)


def test_non_matching_and_other_citation_passages_skipped():
    match1 = "Grimble gave the party a riddle."
    match2 = "Grimble gave the party a quest."
    ps = [
        passage("Grimble gave the party a sword.", location=loc("Road")),        # other heading
        passage(match1),
        passage("Nothing relevant here at all."),                                # no quote
        passage("Grimble gave the party a shield.", file="campaign/other.md"),   # other file
        passage(match2),
    ]
    c = claim(QUOTE)
    spy = Spy(lambda _, t: t == match2)
    got, desc = run_check(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, match1), (c, match2)], spy.calls)


def test_exact_duplicates_not_rechecked_before_later_supporting_passage():
    dup = "Grimble gave the party a riddle."
    good = "Grimble gave the party a quest."
    ps = [passage(dup), passage(dup, score=0.5), passage(dup, score=2.0), passage(good), passage(good)]
    c = claim(QUOTE)
    spy = Spy(lambda _, t: t == good)
    got, desc = run_check(c, ps, support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, dup), (c, good)], spy.calls)


def test_support_check_never_receives_concatenated_text():
    texts = ["Grimble gave the party a riddle.", "Grimble gave the party a quest.",
             "Then Grimble gave the party a map."]
    ps = [passage(t) for t in texts] + [passage("Unrelated chunk in the same section.")]
    c = claim(QUOTE)
    spy = Spy(False)
    got, desc = run_check(c, ps, support_check=spy)
    expect_is(desc, False, got)
    sent = [t for _, t in spy.calls]
    expect_eq(f"texts passed to support_check for {desc}", texts, sent)
    for t in sent:
        assert t in texts, (f"\n  input:    {desc}\n  expected: each support_check text is one raw passage "
                            f"from {texts!r}\n  actual:   {t!r}")


def test_support_check_receives_claim_object_unchanged():
    raw = "Grimble gave the party a quest."
    c = claim(QUOTE, text="Grimble gave a quest.")
    spy = Spy(True)
    run_check(c, [passage(raw)], support_check=spy)
    got = spy.calls[0][0] if spy.calls else None
    expect_eq(f"claim passed to support_check for check_claim({c!r}, [{raw!r}])", c, got)


def test_verify_keeps_claim_when_later_passage_supports_it():
    bad = "Grimble gave the party a riddle."
    good = "Grimble gave the party a quest."
    other = "The road north was muddy and long."
    c1 = claim(QUOTE, text="Grimble gave a quest.")
    c2 = claim("road north was muddy", text="The road was muddy.", location=loc("Road"))
    ps = [passage(bad), passage(other, location=loc("Road")), passage(good)]
    spy = Spy(lambda _, t: t in (good, other))
    got, desc = run_verify(draft("Draft.", c1, c2), ps, support_check=spy)
    expect_eq(desc + " [support_check False for 1st Tavern passage]", answer("verified", c1.text, [c1, c2]), got)
    expect_eq(f"support_check calls for {desc}", [(c1, bad), (c1, good), (c2, other)], spy.calls)


# ============================================================== claim format

MULTI_SENTENCE = [
    "Grimble offered a quest. The party accepted it.",
    "Grimble offered a quest.  The party accepted it.",
    "Grimble offered a quest.\nThe party accepted it.",
    "Grimble offered a quest. The party accepted. The road was long.",
    "Did Grimble offer a quest? Yes, he did.",
    "Grimble offered a quest! Everyone cheered.",
    "Grimble offered a quest; it was hard. The party accepted it anyway.",
]

BLANK = ["", " ", "\n\n", "\t", "\u00a0", "\u2003\u3000", " \r\n "]

SINGLE_SENTENCE = [
    "Grimble gave the party a quest.",
    "Grimble gave the party a quest",                    # no terminal punctuation
    "Did Grimble give the party a quest?",
    "Mr. Grimble gave the party a quest.",
    "Mrs. Grimble gave the party a quest.",
    "Dr. Grimble and St. Ives met the party.",
    "Grimble gave the party items, e.g. a map and a rope.",
    "Grimble gave the party a quest, i.e. a hunt.",
    "Grimble gave the party maps, ropes, etc. before dawn.",
    "J. Grimble gave the party a quest.",
    "J. R. R. Grimble gave the party a quest.",
    "The quest was given by Grimble, J. R.",
    "Grimble gave the party 3.5 coins.",
    "Grimble gave the party 0.25 of the gold and 12.75 silver.",
    "Grimble gave the party a quest worth 1,000.50 coins.",
]


@pytest.mark.parametrize("text", MULTI_SENTENCE)
def test_multi_sentence_claim_rejected_even_if_support_check_true(text):
    raw = "Grimble gave the party a quest."
    c = claim(QUOTE, text=text)
    got, desc = run_check(c, [passage(raw)], support_check=Spy(True))
    expect_is(desc, False, got)


@pytest.mark.parametrize("text", MULTI_SENTENCE)
def test_multi_sentence_claim_rejected_quote_only(text):
    c = claim(QUOTE, text=text)
    got, desc = run_check(c, [passage("Grimble gave the party a quest.")])
    expect_is(desc, False, got)


@pytest.mark.parametrize("text", BLANK, ids=[repr(t) for t in BLANK])
def test_blank_claim_rejected(text):
    c = claim(QUOTE, text=text)
    got, desc = run_check(c, [passage("Grimble gave the party a quest.")], support_check=Spy(True))
    expect_is(desc, False, got)


@pytest.mark.parametrize("text", SINGLE_SENTENCE)
def test_single_sentence_claim_with_abbreviations_initials_decimals_accepted(text):
    c = claim(QUOTE, text=text)
    got, desc = run_check(c, [passage("Grimble gave the party a quest.")])
    expect_is(desc, True, got)


@pytest.mark.parametrize("text", SINGLE_SENTENCE)
def test_single_sentence_claim_accepted_with_support_check(text):
    raw = "Grimble gave the party a quest."
    c = claim(QUOTE, text=text)
    spy = Spy(True)
    got, desc = run_check(c, [passage(raw)], support_check=spy)
    expect_is(desc, True, got)
    expect_eq(f"support_check calls for {desc}", [(c, raw)], spy.calls)


def test_verify_drops_multi_sentence_and_blank_claims():
    raw = "Grimble gave the party a quest."
    bad_multi = claim(QUOTE, text="Grimble offered a quest. The party accepted it.")
    bad_blank = claim(QUOTE, text="   ")
    good = claim(QUOTE, text="Dr. Grimble gave the party 3.5 coins.")
    got, desc = run_verify(draft("Draft.", bad_multi, bad_blank, good), [passage(raw)])
    expect_eq(desc, answer("partial", good.text, [good]), got)


def test_verify_all_malformed_is_not_found():
    raw = "Grimble gave the party a quest."
    cs = [claim(QUOTE, text=""), claim(QUOTE, text="One sentence. Another sentence.")]
    got, desc = run_verify(draft("Draft.", *cs), [passage(raw)], closest_note="campaign/npcs.md")
    expect_eq(desc, answer("not_found", "", [], "campaign/npcs.md"), got)


# ============================================================ summary source

def test_summary_is_first_holding_claim_text_verbatim_with_abbreviation():
    raw = "Grimble gave the party a quest."
    c = claim(QUOTE, text="J. R. Grimble gave the party 3.5 coins, e.g. silver ones.")
    got, desc = run_verify(draft("A different summary.", c), [passage(raw)])
    expect_eq(desc, answer("verified", c.text, [c]), got)


def test_summary_skips_claim_rejected_by_support_check_on_every_passage():
    r1 = "Grimble gave the party a riddle."
    r2 = "Grimble gave the party a quest."
    first = claim(QUOTE, text="Grimble gave a riddle.")
    second = claim("road north was muddy", text="The road was muddy.", location=loc("Road"))
    ps = [passage(r1), passage(r2), passage("The road north was muddy.", location=loc("Road"))]
    spy = Spy(lambda c, _: c != first)
    got, desc = run_verify(draft(first.text, first, second), ps, support_check=spy)
    expect_eq(desc + " [support_check False for first claim]", answer("partial", second.text, [second]), got)


def test_summary_uses_first_claim_held_via_later_passage():
    bad = "Grimble gave the party a riddle."
    good = "Grimble gave the party a quest."
    first = claim(QUOTE, text="Grimble gave a quest.")
    second = claim(QUOTE, text="Grimble gave the party something.")
    spy = Spy(lambda _, t: t == good)
    got, desc = run_verify(draft("Draft.", first, second), [passage(bad), passage(good)], support_check=spy)
    expect_eq(desc, answer("verified", first.text, [first, second]), got)


def test_summary_from_first_holding_claim_when_earlier_claim_malformed():
    raw = "Grimble gave the party a quest."
    first = claim(QUOTE, text="Grimble gave a quest. It was dangerous.")
    second = claim(QUOTE, text="Grimble gave a dangerous quest.")
    third = claim(QUOTE, text="The party received a quest.")
    got, desc = run_verify(draft(first.text, first, second, third), [passage(raw)])
    expect_eq(desc, answer("partial", second.text, [second, third]), got)
