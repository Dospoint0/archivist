"""Verify (docs/contracts/verify.md).

Checks every claim of a draft answer against the passages it cites (D38, D40,
S-18 to S-20) and returns the final typed Answer: verified, partial or
not found. Pure: no I/O, no model loading, no global state (P-70); the retry
loop belongs to the engine.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence

from archivist.types import Answer, Claim, DraftAnswer, Location, Passage

__all__ = ["check_claim", "normalize", "quote_matches", "verify"]

SupportCheck = Callable[[Claim, str], bool]

# Curly quotes, primes and guillemets -> straight quotes; dashes and minus -> '-'.
_TRANSLATION = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032", "'"),
        **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb", '"'),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    }
)

_MIN_WORDS = 3
_MARKDOWN_RUNS = re.compile(r"\*+|_+|`+")
_SENTENCE_BREAK = re.compile(
    r'''(?:[.!?]+["'”’»)\]}*_]*\s+|[。！？]+[」』"'”’»)\]}*_]*\s*)'''
    r'''["'“‘«(\[{「『*_]*(?=\w)'''
)
_PERIOD_WORD = re.compile(r"[^\W\d_]+(?:\.[^\W\d_]+)*\Z")
_ABBREVIATIONS = frozenset(
    "mr mrs ms mx dr prof rev hon sr jr st mt no fig eq vol ch pp ed trans "
    "approx avg dept est misc vs etc inc ltd co corp jan feb mar apr jun jul aug sep sept "
    "oct nov dec ph.d b.sc m.sc".split()
)


def _is_word_char(char: str) -> bool:
    return (
        char.isalpha()
        or char.isdigit()
        or char == "_"
        or unicodedata.category(char).startswith("M")
    )


def _outside_word(text: str, index: int, step: int, *, emphasis: bool) -> bool:
    if emphasis:
        # Adjacent underscores can delimit enclosing emphasis, but not when
        # that underscore run itself touches an intrinsic word character.
        while 0 <= index < len(text) and text[index] == "_":
            index += step
    return not 0 <= index < len(text) or not _is_word_char(text[index])


def _can_close(text: str, start: int, end: int, *, emphasis: bool = False) -> bool:
    return (
        start > 0
        and not text[start - 1].isspace()
        and _outside_word(text, end, 1, emphasis=emphasis)
    )


def _strip_markdown(text: str) -> str:
    runs = list(_MARKDOWN_RUNS.finditer(text))
    if not runs:
        return text

    # Pair code runs by length in linear time. Even spans whose delimiters
    # cannot be removed (e.g. padded code) protect their literal contents.
    next_close: dict[str, int] = {}
    code_closers: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        marker = runs[i][0]
        if marker[0] == "`":
            if marker in next_close:
                code_closers[i] = next_close[marker]
            next_close[marker] = i

    # A single run can close (or open) multiple nested spans. Consume the
    # inner edges of paired runs and preserve any unmatched marker characters.
    removed_left = [0] * len(runs)
    removed_right = [0] * len(runs)
    emphasis: list[int] = []
    openers: dict[str, list[int]] = {"*": [], "_": []}
    code_end = -1
    for i, run in enumerate(runs):
        if i <= code_end:
            continue
        start, end = run.span()
        marker = text[start]
        is_emphasis = marker != "`"
        width = end - start
        can_open = (
            end < len(text)
            and not text[end].isspace()
            and _outside_word(text, start - 1, -1, emphasis=is_emphasis)
        )
        if not is_emphasis:
            if i in code_closers:
                code_end = code_closers[i]
                if can_open and _can_close(text, *runs[code_end].span()):
                    removed_left[i] = removed_left[code_end] = width
            continue
        pending = openers[marker]
        if pending and _can_close(text, start, end, emphasis=True):
            while pending and removed_left[i] < width:
                opener = pending[-1]
                # Unmatched inner delimiters stay literal rather than
                # forming crossing pairs with later runs.
                while emphasis[-1] != opener:
                    openers[text[runs[emphasis.pop()].start()]].pop()
                opening_width = runs[opener].end() - runs[opener].start()
                available = opening_width - removed_left[opener] - removed_right[opener]
                paired = min(available, width - removed_left[i])
                removed_right[opener] += paired
                removed_left[i] += paired
                if paired == available:
                    emphasis.pop()
                    pending.pop()
        if can_open and removed_left[i] < width:
            pending.append(i)
            emphasis.append(i)

    parts: list[str] = []
    last = 0
    for i, run in enumerate(runs):
        if removed_left[i] or removed_right[i]:
            parts.append(text[last : run.start()])
            parts.append(text[run.start() + removed_left[i] : run.end() - removed_right[i]])
            last = run.end()
    if not parts:
        return text
    parts.append(text[last:])
    return "".join(parts)


def normalize(text: str) -> str:
    """Fold Unicode, quotes, dashes and whitespace; strip paired Markdown."""
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects str, got {type(text).__name__}")
    # Map before NFKC too: NFKC turns the double prime U+2033 into two primes.
    text = text.translate(_TRANSLATION)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _strip_markdown(text.translate(_TRANSLATION))
    return " ".join(text.split())


def _quote_ok(quote: str) -> str | None:
    """Return the normalized quote if it has three word tokens and no ellipsis."""
    norm = normalize(quote)
    # NFKC already converted compatibility ellipses, including U+2026.
    if "..." in norm:
        return None
    words = 0
    for token in norm.split():
        if any(char.isalpha() or char.isdigit() for char in token):
            words += 1
            if words == _MIN_WORDS:
                return norm
    return None


def _contains_quote(quote: str, text: str) -> bool:
    """Search normalized text for a match that doesn't clip a word."""
    start = text.find(quote)
    while start != -1:
        end = start + len(quote)
        clipped_start = (
            start > 0 and _is_word_char(quote[0]) and _is_word_char(text[start - 1])
        )
        clipped_end = (
            end < len(text) and _is_word_char(quote[-1]) and _is_word_char(text[end])
        )
        if not (clipped_start or clipped_end):
            return True
        start = text.find(quote, start + 1)
    return False


def quote_matches(quote: str, text: str) -> bool:
    """Check an acceptable quote against one passage at word boundaries."""
    if not isinstance(quote, str) or not isinstance(text, str):
        raise TypeError("quote_matches() expects two str arguments")
    norm = _quote_ok(quote)
    return norm is not None and _contains_quote(norm, normalize(text))


def _check_passages(passages: object) -> tuple[Passage, ...]:
    if isinstance(passages, (str, bytes, bytearray)) or not isinstance(
        passages, Sequence
    ):
        raise TypeError(
            f"passages must be a sequence of Passage, got {type(passages).__name__}"
        )
    for p in passages:
        if not isinstance(p, Passage):
            raise TypeError(f"passages must contain Passage, got {type(p).__name__}")
    return tuple(passages)


def _check_support(support_check: object) -> SupportCheck | None:
    if support_check is not None and not callable(support_check):
        raise TypeError("support_check must be callable or None")
    return support_check  # type: ignore[return-value]


def _group(passages: tuple[Passage, ...]) -> dict[tuple[str, Location], list[str]]:
    """Index raw passage texts by citation without merging them."""
    texts: dict[tuple[str, Location], list[str]] = {}
    for p in passages:
        texts.setdefault((p.file, p.location), []).append(p.text)
    return texts


def _single_sentence(text: str) -> bool:
    """Reject clear sentence breaks, not ambiguous uses of a period."""
    if not text.strip():
        return False
    for boundary in _SENTENCE_BREAK.finditer(text):
        before = text[:boundary.start()]
        if not any(char.isalpha() or char.isdigit() for char in before):
            continue
        separator = boundary[0]
        if separator.startswith("..") and not separator.lstrip(".").startswith(("?", "!")):
            continue  # A pause or ellipsis alone need not end a sentence.
        if separator.startswith(".") and not separator.startswith(("..", ".?", ".!")):
            word = _PERIOD_WORD.search(before)
            if word is not None:
                name = word[0].casefold()
                # Includes single initials and dotted forms such as U.S.,
                # e.g. and a.m. Decimals never match the whitespace boundary.
                if name in _ABBREVIATIONS or all(len(part) == 1 for part in name.split(".")):
                    continue
        return False
    return True


def _holds(
    claim: Claim,
    groups: dict[tuple[str, Location], list[str]],
    normalized: dict[str, str],
    support_check: SupportCheck | None,
) -> bool:
    key = (claim.source.file, claim.source.location)
    texts = groups.get(key)
    if texts is None or not _single_sentence(claim.text):
        return False
    norm_quote = _quote_ok(claim.quote)
    if norm_quote is None:
        return False
    rejected: set[str] = set()
    for raw_text in texts:
        if raw_text in rejected:
            continue
        norm_text = normalized.get(raw_text)
        if norm_text is None:
            norm_text = normalized[raw_text] = normalize(raw_text)
        if not _contains_quote(norm_quote, norm_text):
            continue
        if support_check is None:
            return True
        result = support_check(claim, raw_text)
        if not isinstance(result, bool):
            raise TypeError(
                f"support_check must return bool, got {type(result).__name__}"
            )
        if result:
            return True
        rejected.add(raw_text)
    return False


def check_claim(
    claim: Claim,
    passages: Sequence[Passage],
    *,
    support_check: SupportCheck | None = None,
) -> bool:
    """True iff the claim's quote is found in the passages it cites (VER-2).

    The claim must be a single sentence and match a passage at exactly the
    cited file and location. When supplied, `support_check` must return True
    for at least one of the distinct matching raw passages.
    """
    if not isinstance(claim, Claim):
        raise TypeError(f"claim must be a Claim, got {type(claim).__name__}")
    items = _check_passages(passages)
    support = _check_support(support_check)
    return _holds(claim, _group(items), {}, support)


def verify(
    draft: DraftAnswer,
    passages: Sequence[Passage],
    *,
    support_check: SupportCheck | None = None,
    closest_note: str | None = None,
) -> Answer:
    """Turn a draft answer into the final Answer (D40, S-19, P-69)."""
    if not isinstance(draft, DraftAnswer):
        raise TypeError(f"draft must be a DraftAnswer, got {type(draft).__name__}")
    if closest_note is not None and not isinstance(closest_note, str):
        raise TypeError(
            f"closest_note must be str or None, got {type(closest_note).__name__}"
        )
    items = _check_passages(passages)
    support = _check_support(support_check)

    groups = _group(items)
    normalized: dict[str, str] = {}
    holding = tuple(c for c in draft.claims if _holds(c, groups, normalized, support))

    if not holding:
        return Answer(summary="", claims=(), status="not_found", closest_note=closest_note)
    status = "verified" if len(holding) == len(draft.claims) else "partial"
    return Answer(summary=holding[0].text, claims=holding, status=status)
