"""Offline reference scoring. Index: answer_key, union, covered_text, measure, summarize."""
from collections import defaultdict
from statistics import mean

from scripts.retrieval_variants import Span, excerpt


def answer_key(questions, sources):
    """In pinned question records and chapters. Out required facts with alternate exact spans.

    Reject missing or ambiguous quotations instead of crediting arbitrary occurrences.
    """
    key = {}
    for row in questions:
        facts = []
        for answer in row["answers"]:
            alternatives = []
            for source in answer["sources"]:
                quote = source["quote"]
                text = sources[source["file"]]
                start = text.find(quote)
                if not quote or start < 0 or text.find(quote, start + 1) != -1:
                    raise ValueError(f"Non-unique reference for {row['id']}")
                alternatives.append(Span(source["file"], start, start + len(quote)))
            if not alternatives:
                raise ValueError(f"Missing reference for {row['id']}")
            facts.append(alternatives)
        key[row["id"]] = facts
    return key


def union(rows):
    """In source ranges. Out disjoint coverage so duplicates cannot earn extra credit."""
    result = []
    for r in sorted(rows):
        if result and result[-1].file == r.file and result[-1].end >= r.start:
            prior = result.pop()
            r = Span(r.file, prior.start, max(prior.end, r.end))
        result.append(r)
    return result


def covered_text(reference, spans, sources):
    """In disjoint coverage and one citation. Out whether only whitespace is missing."""
    cursor = reference.start
    text = sources[reference.file]
    for item in spans:
        if item.file != reference.file or item.end <= cursor or item.start >= reference.end:
            continue
        if text[cursor:item.start].strip():
            return False
        cursor = item.end
    return not text[cursor:reference.end].strip()


def measure(rows, facts, sources):
    """In selected ranges and required facts. Out strict and whitespace-tolerant recall, overlap diagnostics and context costs."""
    spans = union(rows)
    size = sum(len(excerpt(sources, r).encode()) for r in rows)
    unique = sum(len(excerpt(sources, r).encode()) for r in spans)
    coverage = []
    for alternatives in facts:
        fractions = []
        for a in alternatives:
            covered = sum(max(0, min(a.end, r.end) - max(a.start, r.start))
                          for r in spans if a.file == r.file)
            fractions.append(covered / (a.end - a.start))
        coverage.append(max(fractions))
    hits = coverage.count(1)
    tolerant = sum(any(covered_text(a, spans, sources) for a in alternatives) for alternatives in facts)
    return dict(items=len(rows), bytes=size, duplicate_bytes=size - unique,
                facts=len(facts), text_hits=tolerant, hits=hits, coverage=coverage,
                score=hits / len(facts) if facts else None)


def summarize(records):
    """In question results. Out separate corpus and complexity reports, excluding negatives from recall."""
    groups = defaultdict(list)
    for corpus, stage, method, metrics in records:
        for group in ("all", f"{metrics['facts']}-fact"):
            groups[corpus, stage, method, group].append(metrics)
    report = []
    for (corpus, stage, method, group), rows in sorted(groups.items()):
        positive = [r for r in rows if r["facts"]]
        total = sum(r["facts"] for r in positive)
        hits = sum(r["hits"] for r in positive)
        text_hits = sum(r["text_hits"] for r in positive)
        report.append(dict(
            corpus=corpus, stage=stage, method=method, group=group,
            questions=len(rows), answerable=len(positive), required=total, hits=hits,
            text_hits=text_hits, text_weighted=text_hits / total if total else None,
            text_complete=sum(r["text_hits"] == r["facts"] for r in positive),
            macro=mean(r["score"] for r in positive) if positive else None,
            weighted=hits / total if total else None,
            complete=sum(r["score"] == 1 for r in positive),
            all_half=sum(min(r["coverage"]) >= 0.5 for r in positive),
            all_overlap=sum(min(r["coverage"]) > 0 for r in positive),
            mean_coverage=mean(mean(r["coverage"]) for r in positive) if positive else None,
            negative_nonempty=sum(not r["facts"] and r["items"] > 0 for r in rows),
            hits_per_kib=1024 * hits / sum(r["bytes"] for r in rows) if any(r["bytes"] for r in rows) else None,
            mean_items=mean(r["items"] for r in rows), mean_bytes=mean(r["bytes"] for r in rows),
            mean_duplicate_bytes=mean(r["duplicate_bytes"] for r in rows)))
        if "baseline_hits" in rows[0]:
            for key in ("hits", "text_hits"):
                deltas = [r[key] - r["baseline_" + key] for r in positive]
                report[-1][key + "_wins"] = sum(d > 0 for d in deltas)
                report[-1][key + "_losses"] = sum(d < 0 for d in deltas)
                report[-1][key + "_completed"] = sum(
                    r[key] == r["facts"] > r["baseline_" + key] for r in positive)
                report[-1][key + "_lost_complete"] = sum(
                    r["baseline_" + key] == r["facts"] > r[key] for r in positive)
    return report
