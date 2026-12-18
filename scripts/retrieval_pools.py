"""Label-free evidence selection on frozen passages.

Index: paragraph_order, finish_pool, balanced, table_priority, supplements, paragraph_trials,
context_trials, window_trials.
"""
import re

from scripts.retrieval_variants import Span, bm25, clauses, excerpt, expand, pack, paragraphs, segments

BUDGET = 2600


def paragraph_order(question, passages, sources):
    """In raw passage offsets. Out the previous round's BM25 paragraph shortlist in relevance order."""
    return bm25(question, paragraphs(passages, sources), sources)[0][:64]


def finish_pool(selected, passages, sources, budget=BUDGET):
    """In a packed pool. Out the same evidence with affordable whitespace gaps restored.

    Only join neighbors inside one retrieved passage. The original ranks win ties,
    and no selected character can be displaced by a join.
    """
    ordered = sorted(selected)
    bridges = []
    for left, right in zip(ordered, ordered[1:]):
        if left.file != right.file or left.end >= right.start:
            continue
        if not any(p.file == left.file and p.start <= left.end and right.start <= p.end for p in passages):
            continue
        if sources[left.file][left.end:right.start].isspace():
            bridges.append(Span(left.file, left.end - 1, right.start + 1))
    return pack([*selected, *bridges], sources, "merge", budget=budget) if bridges else selected


def balanced(question, passages, sources, order):
    """In compound query. Out per-clause byte reservations followed by shared lexical backfill."""
    parts = re.split(r"\b(?:and|versus|whereas|while)\b|;", question, flags=re.I)
    if len(parts) < 2 or any(len(part.split()) < 2 for part in parts):
        return pack(order, sources, "merge")
    reserved = []
    for part in parts:
        local = paragraph_order(part, passages, sources)
        reserved.extend(pack(local, sources, "merge", limit=16 // len(parts), budget=BUDGET // len(parts)))
    return pack([*reserved, *order], sources, "merge")


def table_priority(question, passages, sources):
    """In numbered query and retrieved text. Yield matched semicolon rows with nearest local heading.

    Keep indentation and adjacent matched lines. Never fetch a missing row outside retrieval.
    """
    numbers = set(re.findall(r"\b\d+\b", question))
    if not numbers:
        return
    headers = []
    for block in paragraphs(passages, sources):
        text = excerpt(sources, block)
        if text.count(";") >= 2 and re.match(r"[^\W\d_]", text) and not re.search(r"(?m)^\s*\d+;", text):
            headers.append(block)
    for passage in passages:
        for match in re.finditer(r"(?m)^[ \t]*(\d+)[ \t]*;[^\n]*;[^\n]*$", excerpt(sources, passage)):
            if match[1] not in numbers:
                continue
            row = Span(passage.file, passage.start + match.start(), passage.start + match.end())
            for header in sorted(headers, reverse=True):
                if header.file != row.file or header.end > row.start:
                    continue
                # Across chunk boundaries, examine only the retrieved part of the gap.
                gap = sources[row.file][max(passage.start, header.end):row.start]
                if all(not line.strip() or line.count(";") >= 2 for line in gap.splitlines()):
                    yield header
                break
            yield row


def supplements(question, passages, sources, order, baseline, tables):
    """In a locked baseline. Yield matched rows then alternative uses of the extra 1,300 bytes.

    Clauses approximate premises without consulting reference labels. Keep global
    backfill for simple questions and for candidates too large to fit.
    """
    blocks = list(paragraphs(passages, sources))
    split = clauses(question, blocks, sources)
    windows = list(segments(passages, sources, 5))
    ranked = bm25(question, windows, sources)[0]
    for name, additions in (
        ("table", []),
        ("clauses", split[:64] if split else []),
        ("windows", ranked),
        ("passages", passages),
    ):
        items = baseline + tables + additions + order
        selected = pack(items, sources, "merge", budget=3900)
        yield "budget", f"{name}-3900", finish_pool(selected, passages, sources, 3900)


def paragraph_trials(question, passages, sources, order):
    """In baseline ranking. Out independent packing, clause and larger-budget comparisons."""
    original = pack(order, sources, "merge")
    baseline = finish_pool(original, passages, sources)
    reserved = balanced(question, passages, sources, order)
    tables = list(table_priority(question, passages, sources))
    outputs = [("control", "paragraphs", original), ("pool", "baseline", baseline)]
    for name, selected in (
        ("reserved", reserved),
        ("table", pack(tables + order, sources, "merge")),
        ("table-reserved", pack(tables + reserved + order, sources, "merge")),
        ("eight", pack(order, sources, "merge", limit=8)),
    ):
        outputs.append(("pool", name, finish_pool(selected, passages, sources)))
    for budget in (3900, 5200):
        larger = pack(baseline + order, sources, "merge", budget=budget)
        outputs.append(("budget", f"extend-{budget}", finish_pool(larger, passages, sources, budget)))
    outputs.extend(supplements(question, passages, sources, order, baseline, tables))
    return outputs


def context_trials(question, passages, sources, order):
    """In frozen passages. Out three-sentence and mixed granularity rankings at equal cost ceilings."""
    triples = bm25(question, segments(passages, sources, 3), sources)[0][:64]
    mixed = [item for pair in zip(order, triples) for item in pair]
    mixed.extend(order[len(triples):] + triples[len(order):])
    return [("pool", name, finish_pool(pack(items, sources, "merge"), passages, sources))
            for name, items in (("sentences-3", triples), ("interleaved", mixed))]


def window_trials(question, passages, sources, windows):
    """In original eligible windows. Out lexical anchors expanded to containing paragraphs."""
    anchors = bm25(question, windows, sources)[0][:64]
    blocks = sorted(set(paragraphs(passages, sources)))
    selected = pack(expand(anchors, blocks), sources, "merge")
    return [("pool", "expanded", finish_pool(selected, passages, sources))]
