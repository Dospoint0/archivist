# Verify — contract

[Current CLI preset](../research/no-switch.md#runtime-contract) (2026-12-19). Default excerpts are copied directly by ID after a separate relevance check. The draft verification rules below apply only when no selector is supplied.

Module: `archivist.verify` (Python; VER-7, P-67). Read docs/contracts/common.md and docs/contracts/types.md first.
SPEC: D17, D38, D40, D47, D48, D77; sweep S-16, S-18, S-19, S-20. Provisional: P-67 to P-70.

## Functions

```python
def normalize(text: str) -> str
def quote_matches(quote: str, text: str) -> bool
def check_claim(claim: Claim, passages: Sequence[Passage], *,
                support_check: Callable[[Claim, str], bool] | None = None) -> bool
def verify(draft: DraftAnswer, passages: Sequence[Passage], *,
           support_check: Callable[[Claim, str], bool] | None = None,
           closest_note: str | None = None) -> Answer
```

## Behaviour
- **normalize (S-18, S-31, P-68/P-84).** Unicode NFKC; casefold; curly single quotes (‘ ’ ‚ ‛ ′) → `'`, curly double quotes (“ ” „ ‟ ″ « ») → `"`; dashes and minus (‐ ‑ ‒ – — ― −) → `-`; collapse whitespace (including NBSP). Strip paired Markdown emphasis (`*`, `_`, `**`, `__`, `***`, `___`) and backtick runs when their outer edges are at non-word boundaries and enclosed text has no bordering whitespace; don't strip literal markers inside identifiers (such as `f_ile`), lone symbols, or markers inside code spans.
- **quote_matches (S-31, P-84).** No ellipsis (`...` or `…`, including their NFKC equivalents); at least three whitespace-delimited tokens containing a Unicode letter or digit; an exact normalized substring with no clipped word at either end (word characters are Unicode letters/digits/combining marks and `_`; reject if both characters on either side of an endpoint are word characters).
- **check_claim (VER-2, S-31).** Match `file` and `location` exactly. Require a matching quote within one cited passage (never concatenate chunks). When `support_check` is supplied, check distinct matching raw passages in order until one supports the claim or all fail (S-20, D17); a false verdict for one passage must not reject a later supporting passage. The engine supplies an extractive evidence check when a D77-qualified semantic checker is unavailable (S-30); this pure function still supports quote-only verification.
- **Claim format (S-33, P-120).** Reject blank text and clearly multi-sentence claim text before accepting it, so the opening sentence derived from a claim stays a single sentence. Use a conservative sentence boundary approximation (not a claim of full multilingual segmentation); common abbreviations, initials and decimal numbers must not by themselves make a claim fail. Paired Markdown includes nested emphasis and should not erase any intrinsic word characters.
- **verify (D40, S-19, S-30, P-69).** Claims are checked in order. Never copy the draft summary (it has no independent citation).
  - At least one claim and all hold → `status="verified"`, `summary` = text of the first holding claim, all claims, `closest_note=None`.
  - Some hold → `status="partial"`, only the holding claims (original order), `summary` = text of the first holding claim, `closest_note=None`.
  - None hold, or the draft has no claims → `status="not_found"`, `summary=""`, `claims=()`, `closest_note` = the given `closest_note`.
- **Purity (P-70).** No I/O, no model loading, no globals; the retry loop (one retry with failed claims fed back, D40) belongs to the engine. Inputs are never mutated. Wrong argument types raise `TypeError` or `pydantic.ValidationError`.
- Fast: verifying 50 claims against 50 passages of 2 000 characters takes well under 50 ms.
