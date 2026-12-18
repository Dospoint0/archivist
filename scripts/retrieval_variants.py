"""CPU-only candidate experiments. No answer keys or model calls.

Index: Span, span, excerpt, bm25, diverse, complementary, paragraphs, structured, expand, pack, segments, clauses, trials.
"""
import math
import re
from collections import Counter
from typing import NamedTuple

from scripts.evidence_pool import sentences


class Span(NamedTuple):
    file: str
    start: int
    end: int


def span(row):
    """In frozen row. Out absolute character coordinates for comparing different segmentations."""
    return Span(row["file"], row["start"], row["end"])


def excerpt(sources, item):
    """In chapters and span. Out original slice, rejecting invalid citation bounds."""
    text = sources[item.file]
    if not 0 <= item.start < item.end <= len(text):
        raise ValueError(f"Invalid span {item}")
    return text[item.start:item.end]


def bm25(question, items, sources):
    """In query and eligible spans. Out deterministic BM25 order and token sets for diversity."""
    docs = {item: Counter(re.findall(r"\w+", excerpt(sources, item).casefold())) for item in items}
    if not docs:
        return [], {}
    frequency = Counter(word for doc in docs.values() for word in doc)
    query = sorted(set(re.findall(r"\w+", question.casefold())))
    average = sum(doc.total() for doc in docs.values()) / len(docs) or 1
    scores = {}
    for item, doc in docs.items():
        length = 1.2 * (0.25 + 0.75 * doc.total() / average)
        scores[item] = sum(math.log((len(docs) + 1) / (frequency[w] + 0.5))
                           * doc[w] * 2.2 / (doc[w] + length) for w in query if w in doc)
    return sorted(docs, key=lambda r: (-scores[r], r)), {r: set(d) for r, d in docs.items()}


def diverse(items, tokens):
    """In lexical shortlist and term sets. Yield rank-based MMR order to penalize repeated context."""
    scores = {r: 1 - i / len(items) for i, r in enumerate(items)}
    redundancy = dict.fromkeys(items, 0.0)
    while scores:
        best = max(scores, key=lambda r: 0.7 * scores[r] - 0.3 * redundancy[r])
        yield best
        del scores[best]
        for r in scores:
            similarity = len(tokens[r] & tokens[best]) / max(1, len(tokens[r] | tokens[best]))
            redundancy[r] = max(redundancy[r], similarity)


def complementary(question, items, tokens):
    """In ranked shortlist. Yield excerpts covering new query terms first, then resume lexical order."""
    remaining = set(re.findall(r"\w+", question.casefold()))
    pending = list(items)
    while pending and remaining:
        best = max(pending, key=lambda r: len(tokens[r] & remaining))
        if not tokens[best] & remaining:
            break
        yield best
        pending.remove(best)
        remaining -= tokens[best]
    yield from pending


def paragraphs(ranked, sources):
    """In retrieved passages. Yield paragraph slices within passage boundaries, including long sentences."""
    for r in ranked:
        for match in re.finditer(r"\S.*?(?=\n\s*\n|\Z)", excerpt(sources, r), re.S):
            yield Span(r.file, r.start + match.start(), r.start + match.end())


def structured(blocks, sources):
    """In paragraph spans. Yield blocks retaining a preceding table header or Markdown heading."""
    prior = None
    for block in blocks:
        current = block
        if prior and prior.file == block.file and prior.end <= block.start:
            gap = sources[block.file][prior.end:block.start]
            header = excerpt(sources, prior)
            table = header.count(";") >= 2 and excerpt(sources, block).splitlines()[0].count(";") >= 2
            if not gap.strip() and (table or header.startswith("#")):
                current = Span(block.file, prior.start, block.end)
        yield current
        prior = block


def expand(items, blocks):
    """In ranked matches. Yield containing paragraph when available, retaining cross-block matches."""
    for r in items:
        yield next((b for b in blocks if b.file == r.file and b.start <= r.start and b.end >= r.end), r)
        # Preserve a smaller fallback when a whole paragraph exceeds the remaining budget.
        yield r


def pack(items, sources, mode, limit=16, budget=2600):
    """In ranked spans and hard UTF-8 budget. Out ordered excerpts with optional overlap handling."""
    result = []
    for item in dict.fromkeys(items):
        hits = [i for i, r in enumerate(result) if r.file == item.file
                and r.start < item.end and item.start < r.end]
        if hits and mode == "skip":
            continue
        proposal = result.copy()
        if hits and mode == "merge":
            overlaps = [result[i] for i in hits] + [item]
            proposal[hits[0]] = Span(item.file, min(r.start for r in overlaps), max(r.end for r in overlaps))
            for i in reversed(hits[1:]):
                del proposal[i]
        else:
            proposal.append(item)
        if len(proposal) <= limit and sum(len(excerpt(sources, r).encode()) for r in proposal) <= budget:
            result = proposal
        if len(result) == limit and mode != "merge":
            break
    return result


def segments(ranked, sources, width):
    """In retrieved passages and sentence count. Yield sliding windows, retaining long sentences."""
    for r in ranked:
        offsets = list(sentences(excerpt(sources, r)))
        for i, (start, _) in enumerate(offsets):
            end = offsets[min(i + width, len(offsets)) - 1][1]
            yield Span(r.file, r.start + start, r.start + end)


def clauses(question, items, sources):
    """In compound query. Out interleaved rankings for distinct clauses, or None for simple queries."""
    parts = [part.strip() for part in re.split(r"\b(?:and|versus|whereas|while)\b|;", question, flags=re.I)]
    if len(parts) < 2 or any(len(part.split()) < 2 for part in parts):
        return None
    orders = [bm25(part, items, sources)[0] for part in parts]
    return list(dict.fromkeys(r for group in zip(*orders) for r in group))


def trials(snapshot, sources, scores=None):
    """In frozen question and raw chapters. Yield stage, method and exact spans for paired comparisons."""
    ranked = list(map(span, snapshot["ranked"]))
    cached = list(map(span, snapshot["windows"]))
    all_items = cached + list(map(span, snapshot["unscored"]))
    yield "input", "retrieved", ranked
    yield "input", "eligible", all_items
    yield "shortlist", "original-64", cached
    yield "pool", "original-jina", list(map(span, snapshot["pool"]))
    yield "pool", "original-jina-merge", pack(cached, sources, "merge")
    lexical, tokens = bm25(snapshot["question"], all_items, sources)
    for size in (32, 64, 128, 256):
        yield "shortlist", f"bm25-{size}", lexical[:size]
    top = lexical[:64]
    merged = pack(top, sources, "merge")
    yield "pool", "bm25-merge", merged
    for mode in ("keep", "skip"):
        yield "pool", f"bm25-{mode}", pack(top, sources, mode)
    blocks = sorted(set(paragraphs(ranked, sources)))
    ordered, _ = bm25(snapshot["question"], blocks, sources)
    paragraph_pool = pack(ordered[:64], sources, "merge")
    yield "pool", "paragraphs", paragraph_pool
    layout = list(structured(blocks, sources))
    if layout != blocks:
        order, _ = bm25(snapshot["question"], layout, sources)
        structured_pool = pack(order[:64], sources, "merge")
    else:
        structured_pool = paragraph_pool
    yield "pool", "structured", structured_pool
    yield "pool", "expanded", pack(expand(top, blocks), sources, "merge")
    yield "pool", "diverse", pack(diverse(top, tokens), sources, "merge")
    yield "pool", "query-coverage", pack(complementary(snapshot["question"], top, tokens), sources, "merge")
    split = clauses(snapshot["question"], lexical, sources)
    yield "pool", "clauses", pack(split[:64], sources, "merge") if split else merged
    singles = list(segments(ranked, sources, 1))
    for width, spans in ((1, singles), (3, segments(ranked, sources, 3))):
        order, _ = bm25(snapshot["question"], spans, sources)
        yield "pool", f"sentences-{width}", pack(order[:64], sources, "merge")
    pairs = singles + list(segments(ranked, sources, 2))
    lengths = {r: len(excerpt(sources, r).encode()) for r in pairs}
    for cap in (300, 1200):
        eligible = [r for r, size in lengths.items() if size <= cap]
        order, _ = bm25(snapshot["question"], eligible, sources)
        yield "pool", f"window-{cap}", pack(order[:64], sources, "merge")
    if scores is not None:
        for label, subset in (("64", top), ("all", lexical)):
            ordered = sorted(subset, key=lambda r: (-scores[r], r))
            yield "pool", f"jina-{label}", pack(ordered, sources, "merge")
    for count, budget in ((8, 2600), (32, 2600), (16, 5200), (32, 10400)):
        yield "budget", f"merge-{count}-{budget}", pack(top, sources, "merge", count, budget)
