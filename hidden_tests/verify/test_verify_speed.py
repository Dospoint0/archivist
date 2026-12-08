"""archivist.verify speed: 50 claims x 50 passages of 2 000 characters in under 50 ms."""

from __future__ import annotations

import random
import time

from archivist.types import Answer
from archivist.verify import verify

from verify_helpers import claim, draft, expect_eq, loc, passage

N_CLAIMS = 50
N_PASSAGES = 50
PASSAGE_CHARS = 2000
RUNS = 5
LIMIT_S = 0.050

VOCAB = [
    "the", "party", "met", "**Grimble**", "_gnome_", "`hat`", "Straße", "naïve", "café",
    "“quoted”", "it’s", "road—north", "Москва", "καλημέρα", "東京", "ﬁnal", "ＡＢＣ", "old",
    "man", "said", "quest", "xyz", "crown", "oak", "beneath", "tavern", "song", "bard", "-",
    "and", "of", "a", "to", "in", "was", "long", "muddy", "Ünïcödé", "«guillemets»", "x²",
]
SEPARATORS = [" ", " ", " ", " ", "\n", "  ", "\u00a0", "\n\n", "\t"]


def build_inputs():
    rng = random.Random(20261208)
    passages, claims, expected_ok = [], [], []
    for i in range(N_PASSAGES):
        tokens = [rng.choice(VOCAB) for _ in range(400)]
        parts = []
        for t in tokens:
            parts.append(t)
            parts.append(rng.choice(SEPARATORS))
        text = "".join(parts)[:PASSAGE_CHARS]
        expect_eq(f"seeded passage {i} length", PASSAGE_CHARS, len(text))
        location = loc(f"Part {i}") if i % 3 == 0 else loc(page=i + 1) if i % 3 == 1 else \
            loc(timestamp=f"00:{i:02d}:{(i * 7) % 60:02d}")
        file = f"book/chapter{i:02d}.md"
        passages.append(passage(text, file=file, location=location, score=1.0 / (i + 1)))
        # quote: 12 consecutive tokens from the first ~100 tokens (well inside 2 000 chars)
        start = rng.randrange(0, 90)
        quote = " ".join(tokens[start:start + 12])
        holds = i % 5 != 0
        if not holds:
            quote += " zzqxv"  # not in any passage
        claims.append(claim(quote, text=f"Claim {i}.", file=file, location=location))
        expected_ok.append(holds)
    # claims in a different order from passages
    order = list(range(N_CLAIMS))
    rng.shuffle(order)
    claims = [claims[k] for k in order]
    expected_ok = [expected_ok[k] for k in order]
    return draft("Speed test.", *claims), passages, claims, expected_ok


def test_verify_50_claims_50_passages_under_50ms():
    d, ps, claims, ok = build_inputs()
    held = [c for c, good in zip(claims, ok) if good]
    expected = Answer(summary=held[0].text, claims=tuple(held), status="partial", closest_note=None)
    desc = (f"verify(draft with {N_CLAIMS} claims (12-word quotes, {N_CLAIMS - len(held)} failing), "
            f"{N_PASSAGES} passages x {PASSAGE_CHARS} chars, each with its own citation)")
    # Warm up separately, then use the best wall time to discount scheduler pauses.
    expect_eq(desc, expected, verify(d, ps))
    times = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        result = verify(d, ps)
        times.append(time.perf_counter() - t0)
        expect_eq(desc, expected, result)
    best = min(times)
    assert best < LIMIT_S, (
        f"\n  input:    {desc}\n  expected: best of {RUNS} runs < {LIMIT_S * 1000:.0f} ms"
        f"\n  actual:   best {best * 1000:.2f} ms (all runs: {[round(t * 1000, 2) for t in times]} ms)"
    )
