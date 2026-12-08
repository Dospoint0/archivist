"""archivist.verify.normalize: each normalisation rule (S-18, P-68)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from archivist.verify import normalize

from verify_helpers import expect_eq, expect_raises

CASES = [
    # NFKC
    ("\ufb01ne", "fine"),                       # ligature fi
    ("ＡＢＣ１２３", "abc123"),                  # fullwidth
    ("Ⅻ", "xii"),                               # roman numeral -> XII -> casefolded
    ("e\u0301te", "\u00e9te"),                  # decomposed e + acute -> composed é
    ("x\u00b2", "x2"),                          # superscript two
    ("wait\u2026", "wait..."),                  # horizontal ellipsis -> three dots
    # casefold (not just lower)
    ("Hello WORLD", "hello world"),
    ("STRASSE Straße", "strasse strasse"),
    ("ÜNÏCÖDÉ", "ünïcödé"),
    ("ΚΑΛΗΜΕΡΑ ΚΟΣΜΕ", "καλημερα κοσμε"),
    ("МОСКВА", "москва"),
    # ASCII quotes, other punctuation kept
    ("'x' \"y\"", "'x' \"y\""),
    ("Hi, there! (ok)? [a] {b} #c: d; e/f", "hi, there! (ok)? [a] {b} #c: d; e/f"),
    ("a-b", "a-b"),
    # paired Markdown delimiters removed; literal punctuation retained
    ("*italic* **bold** ***both***", "italic bold both"),
    ("_italic_ __bold__ ___both___", "italic bold both"),
    ("(_one_), **two words**!", "(one), two words!"),
    ("`code` and ``x`y``", "code and x`y"),
    ("`**literal**` and `f_ile`", "**literal** and f_ile"),
    ("`` `x` ``", "`` `x` ``"),                  # padded outer code span retains its inner markers
    ("snake_case f*ile f_ile", "snake_case f*ile f_ile"),
    ("pre**fix** **fix**post pre`fix` `fix`post", "pre**fix** **fix**post pre`fix` `fix`post"),
    ("a * b _ c ` d", "a * b _ c ` d"),
    ("***", "***"),
    ("** padded ** and _ inner _", "** padded ** and _ inner _"),
    ("unclosed *word", "unclosed *word"),
    # whitespace
    ("a \t\n\r\u00a0\u2003 b", "a b"),
    ("a\n\nb", "a b"),
    ("a\u00a0b", "a b"),
    ("a\tb", "a b"),
    ("a\r\nb", "a b"),
    ("  lead and trail \n", "lead and trail"),
    ("\n\n x \n\n", "x"),
    ("", ""),
    (" \n\t\u00a0 ", ""),
    ("a  b   c    d", "a b c d"),
    # combined
    ("  **“Grimble”** — the\u00a0GNOME’s   `hat`\n", "\"grimble\" - the gnome's hat"),
    ("Er sagte: „Die Straße ist lang“.", "er sagte: \"die strasse ist lang\"."),
]

SINGLE_QUOTES = ["\u2018", "\u2019", "\u201a", "\u201b", "\u2032"]          # ‘ ’ ‚ ‛ ′
DOUBLE_QUOTES = ["\u201c", "\u201d", "\u201e", "\u201f", "\u2033", "\u00ab", "\u00bb"]  # “ ” „ ‟ ″ « »
DASHES = ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]  # ‐ ‑ ‒ – — ― −


@pytest.mark.parametrize("text,expected", CASES)
def test_normalize_rule(text, expected):
    expect_eq(f"normalize({text!r})", expected, normalize(text))


@pytest.mark.parametrize("ch", SINGLE_QUOTES, ids=[f"U+{ord(c):04X}" for c in SINGLE_QUOTES])
def test_curly_single_quote_becomes_apostrophe(ch):
    text = f"It{ch}s {ch}here{ch}"
    expect_eq(f"normalize({text!r})", "it's 'here'", normalize(text))


@pytest.mark.parametrize("ch", DOUBLE_QUOTES, ids=[f"U+{ord(c):04X}" for c in DOUBLE_QUOTES])
def test_curly_double_quote_becomes_straight(ch):
    text = f"Say {ch}Hi{ch}"
    expect_eq(f"normalize({text!r})", 'say "hi"', normalize(text))


@pytest.mark.parametrize("ch", DASHES, ids=[f"U+{ord(c):04X}" for c in DASHES])
def test_dash_becomes_hyphen(ch):
    text = f"A{ch}B {ch} C"
    expect_eq(f"normalize({text!r})", "a-b - c", normalize(text))


def test_returns_str():
    out = normalize("Hello")
    expect_eq("type(normalize('Hello'))", str, type(out))


def test_output_has_no_double_space_and_no_edge_space():
    text = " \u00a0**A**  \n _b_ \t `c` \u2003 *  d \r\n"
    out = normalize(text)
    ok = "  " not in out and out == out.strip()
    assert ok, f"\n  input:    normalize({text!r})\n  expected: 'a b c * d' (single spaces, stripped)\n  actual:   {out!r}"
    expect_eq(f"normalize({text!r})", "a b c * d", out)


def test_input_string_unchanged():
    text = "**Grimble** — the GNOME"
    copy = str(text)
    normalize(text)
    expect_eq("text after normalize(text)", copy, text)


@pytest.mark.parametrize("bad", [None, 123, b"bytes", ["a", "b"]])
def test_wrong_type_raises(bad):
    expect_raises(lambda: normalize(bad), f"normalize({bad!r})", (TypeError, ValidationError))
