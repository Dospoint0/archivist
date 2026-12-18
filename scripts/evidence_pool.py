"""Freeze matched evidence inputs before any selector runs.

Index: sentences, windows, freeze, replay, coverage.
"""
import math
import re
from time import perf_counter_ns

from archivist.search import SearchResult, search
from scripts.benchmark_gguf import RETRIEVAL_K
from scripts.evidence_trace import candidate, passage_from_row, ranked, resolve

MAX_WINDOWS = 64
MAX_BYTES = 2600
MAX_ITEMS = 16
WINDOW_BYTES = 600


def sentences(text):
    """In raw chunk. Yield trimmed local offsets without normalizing punctuation or whitespace."""
    start = 0
    for match in re.finditer(r"""[.!?]["'”’)]*(?=\s|$)|\n\s*\n|\Z""", text):
        span = text[start:match.end()]
        if span.strip():
            yield start + len(span) - len(span.lstrip()), start + len(span.rstrip())
        start = match.end()


def windows(sources, passages, rows):
    """In ranked chunks. Out unique single and adjacent sentence slices interleaved across ranks."""
    groups = []
    seen = set()
    for passage, row in zip(passages, rows, strict=True):
        spans = list(sentences(passage.text))
        group = []
        for i, (left, _) in enumerate(spans):
            for _, right in spans[i:i + 2]:
                begin, end = left + row["start"], right + row["start"]
                key = passage.file, begin, end
                if key not in seen and len(passage.text[left:right].encode()) <= WINDOW_BYTES:
                    seen.add(key)
                    group.append((passage, begin, end))
        groups.append(group)
    interleaved = [group[i] for i in range(max(map(len, groups), default=0))
                   for group in groups if i < len(group)]
    omitted = [dict(file=p.file, start=a, end=b) for p, a, b in interleaved[MAX_WINDOWS:]]
    return [candidate(sources, *args) for args in interleaved[:MAX_WINDOWS]], omitted


def freeze(question, index, ranker, sources):
    """In unlabeled question. Out reusable retrieval, segmentation and candidate rankings with limits and costs."""
    start = perf_counter_ns()
    found = search(question, index, ranker, top_k=RETRIEVAL_K)
    retrieved = perf_counter_ns()
    rows = ranked(sources, found.passages)
    items, omitted = windows(sources, found.passages, rows)
    segmented = perf_counter_ns()
    scores = ranker.score(question, [r["text"] for r in items]) if items else ()
    for item, score in zip(items, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError("invalid candidate score")
        item["score"] = score
    items.sort(key=lambda r: -r["score"])
    pool = []
    remaining = MAX_BYTES
    for item in items:
        cost = len(item["text"].encode())
        if len(pool) < MAX_ITEMS and cost <= remaining:
            pool.append(item)
            remaining -= cost
    spans = [{k: r[k] for k in ("file", "start", "end", "score")} for r in items]
    return dict(question=question, ranked=rows, closest_note=found.closest_note, pool=pool,
                windows=spans, unscored=omitted, omitted=len(items) + len(omitted) - len(pool),
                retrieval_ns=retrieved - start, segmentation_ns=segmented - retrieved,
                reranking_ns=perf_counter_ns() - segmented)


def replay(question, frozen, sources):
    """In saved retrieval. Out original typed result after checking identity and exact citations."""
    if question != frozen["question"]:
        raise ValueError("frozen question mismatch")
    for rows in (frozen["ranked"], frozen["pool"]):
        resolve(sources, rows, [r["id"] for r in rows])
    return SearchResult(passages=tuple(passage_from_row(r) for r in frozen["ranked"]),
                        closest_note=frozen["closest_note"])


def coverage(frozen, file, start, end):
    """In adjudicated premise offsets. Out earliest missing stage for offline diagnostics only."""
    def contains(rows):
        """In source spans. Out whether one contiguous slice holds the full premise."""
        return any(r["file"] == file and r["start"] <= start < end <= r["end"] for r in rows)

    if not contains(frozen["ranked"]):
        return "retrieval"
    if not contains(frozen["windows"]):
        return "window_limit" if contains(frozen["unscored"]) else "segmentation"
    return "available" if contains(frozen["pool"]) else "presentation_limit"
