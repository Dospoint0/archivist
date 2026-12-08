"""archivist.verify.quote_matches: ellipsis rule, 3-word rule, normalised substring (S-18, P-68)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from archivist.verify import quote_matches

from verify_helpers import expect_is, expect_raises

TRUE_CASES = [
    ("the old man", "Once the old man said hi."),
    ("a b c", "a b c"),                                       # exactly three words
    ("The OLD Man", "the old man"),                           # casefold
    ("the old man", "THE OLD MAN"),
    ("“Grimble” – the gnome", '"Grimble" - the gnome'),       # curly vs straight, dash
    ('"Grimble" - the gnome', "“Grimble” — the gnome"),
    ("it's the gnome", "it’s the gnome"),
    ("Grimble the gnome", "**Grimble** the _gnome_"),         # markdown in text
    ("**Grimble** the `gnome`", "Grimble the gnome"),         # markdown in quote
    ("Grimble the gnome", "Grimble\nthe\n\n   gnome"),        # line breaks in text
    ("Grimble the gnome", "Grimble\u00a0the\tgnome"),         # NBSP, tab
    ("  the old man  ", "the old man"),                       # quote padded
    ("of line next", "end of line\nnext line"),               # across a line break
    ("the old man", "[the old man], too"),                  # punctuation adjacent to complete words
    ("-the old man", "said-the old man."),                  # quote starts at non-word punctuation
    ("the old man!", "the old man!next"),                   # quote ends at non-word punctuation
    ("go ٣ 字", "Now go ٣ 字."),                            # Unicode digits and letters count
    ("the * old man", "the * old man"),                     # punctuation doesn't disqualify 3 real tokens
    ("use f_ile now", "use `f_ile` now"),                    # literal identifier kept inside code
    ("show `**literal**` here", "Show ``**literal**`` here."),
    ("\ufb01nal \ufb01ve words", "final five words"),         # NFKC on quote
    ("final five words", "\ufb01nal \ufb01ve words"),         # NFKC on text
    ("die STRASSE ist lang", "Er sagte: „Die Straße ist lang“."),
    ("Москва — столица России", "москва - столица россии"),
    ("καλημέρα κόσμε φίλε", "Καλημέρα κόσμε φίλε μου"),
    ("wait . . . what now", "wait . . . what now"),           # spaced dots are not an ellipsis
    ("the old man", "… the old man ..."),                      # ellipses in source text are fine
    ("a-b c-d e-f", "x a-b c-d e-f y"),
]

FALSE_CASES = [
    # fewer than 3 normalised words
    ("old man", "the old man"),
    ("man", "man"),
    ("", "anything at all"),
    ("   ", "   "),
    ("\n\t", "a b c"),
    ("**the** old", "the old man"),
    ("the * old", "the * old"),             # punctuation is not a real token
    ("* the old *", "* the old *"),
    ("old -- man", "old -- man"),
    ("old \u0338 man", "old \u0338 man"),     # isolated combining mark is not a real token
    ("the_old man", "the_old man"),         # underscore is not a whitespace separator
    ("the-old man", "the-old man"),         # neither is a hyphen
    # ellipsis, even if text contains it verbatim
    ("the old ... man", "the old ... man"),
    ("the old … man", "the old … man"),
    ("the old man...", "the old man..."),
    ("the old man....", "the old man...."),
    ("…the old man", "…the old man"),
    ("the old man said … hello there", "the old man said … hello there"),
    ("the old...man said", "the old...man said"),
    ("the old man．．．", "the old man..."),   # fullwidth NFKC equivalents
    ("the old man‥.", "the old man..."),     # NFKC two-dot leader plus period
    # normalized substring but clipped at one or both ends
    ("rimble the gno", "grimble the gnome"),
    ("rimble the gnome", "grimble the gnome"),
    ("grimble the gno", "grimble the gnome"),
    ("the old man", "prefix_the old man"),
    ("the old man", "the old man_suffix"),
    ("the old man", "٣the old man"),
    ("the old man", "the old man界"),
    ("the old man", "the old man\u0338"),
    ("the old man", "x\u0338the old man"),
    # not a substring
    ("use file now", "use f_ile now"),
    ("use file now", "use f*ile now"),
    ("show literal here", "show `**literal**` here"),
    ("the old woman", "the old man"),
    ("the old man said hello", "the old man"),
    ("the old man", ""),
    ("the oldman said", "the old man said"),
    ("the old man", "the old\u200bman"),
    ("man old the", "the old man"),
]


@pytest.mark.parametrize("quote,text", TRUE_CASES)
def test_quote_matches_true(quote, text):
    expect_is(f"quote_matches({quote!r}, {text!r})", True, quote_matches(quote, text))


@pytest.mark.parametrize("quote,text", FALSE_CASES)
def test_quote_matches_false(quote, text):
    expect_is(f"quote_matches({quote!r}, {text!r})", False, quote_matches(quote, text))


def test_long_quote_in_long_text():
    text = ("Intro line.\n\n## Tavern\n\nThe party met **Grimble** at the “Prancing Pony”. "
            "He offered them the xyz quest — a hunt for the lost crown.\n") * 3
    quote = 'he offered them the XYZ quest - a hunt for the lost crown'
    expect_is(f"quote_matches({quote!r}, {text!r})", True, quote_matches(quote, text))


@pytest.mark.parametrize("quote,text", [(None, "a b c"), ("a b c", None), (1, "a b c"),
                                        ("a b c", b"a b c"), (b"a b c", "a b c")])
def test_wrong_type_raises(quote, text):
    expect_raises(lambda: quote_matches(quote, text), f"quote_matches({quote!r}, {text!r})",
                  (TypeError, ValidationError))
