"""Paired evidence scores and separate export for semantic review of complex answers.

Index: decode, evaluate, citations, checked_gate, results, summarize, main.
"""
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from scripts.benchmark_notes import dataset
from scripts.freeze_scaled_search import fixture
from scripts.reader_replay import COMPLEX, arguments, previous, requests
from scripts.retrieval_scores import answer_key
from scripts.score_placement import hits


def decode(response, count, single=False):
    """In a completed selection. Out distinct one-based IDs, empty for decline or None for invalid."""
    if response["finish_reason"] != "stop":
        return None
    text = response["text"].strip()
    if text == "0":
        return []
    body = r"[1-9][0-9]*"
    sequence = rf"{body}(?:\s*,\s*{body})*"
    if not re.fullmatch(rf"{sequence}|\[{sequence}\]|\[{body}\](?:\s*,?\s*\[{body}\])*", text):
        return None
    ids = list(map(int, re.findall(body, text)))
    if (single and len(ids) != 1) or max(ids) > count or len(set(ids)) != len(ids):
        return None
    return ids


def evaluate(ids, rows, refs):
    """In IDs and annotated premises. Return evidence coverage separately from irrelevant selections."""
    selected = [rows[i - 1] for i in ids or []]
    covered = hits(refs, selected)
    extra = sum(not hits(refs, [row]) for row in selected)
    return dict(ids=ids, found=covered, extra=extra, required=len(refs),
                correct=(covered == len(refs) and not extra) if refs else ids == [])


def citations(response, rows, refs):
    """In generated prose. Check trailing bracketed IDs against premises without grading the reasoning."""
    match = re.search(r"(\[[0-9, ]+\](?:\s*,?\s*\[[0-9, ]+\])*)[.!]?\s*$", response["text"])
    ids = decode(dict(response, text=match[1]), len(rows)) if match else None
    return evaluate(ids, rows, refs)


def checked_gate(directory, method="qwen_all_check"):
    """In frozen reviewer traces. Out unique scaled decisions, excluding original questions."""
    gate = {}
    with (directory / "final-traces.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["method"] != method or row["split"] == "original":
                continue
            key = row["trial"], row["key"], row["question"]
            if key in gate:
                raise ValueError(f"duplicate reviewer decision {key}")
            gate[key] = row["number"], row["invalid"]
    return gate


def results(args):
    """In frozen requests and completed cache. Pair each line with gold only after generation."""
    original = args.stage == "original"
    if original:
        _, cases, gold = dataset()
    else:
        docs, cases = fixture(args.root, 100)
        gold = answer_key(cases, docs)
    labels = {case["id"]: case for case in cases}
    cache = previous(args)
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for digest, response, seconds in db.execute("SELECT digest,response,seconds FROM outputs"):
            cache[digest] = json.loads(response), seconds
    gate = checked_gate(args.directory) if args.stage == "answer" and args.reader == "tiny" else {}
    indices = Counter()
    for item, text in requests(args):
        key = item["key"]
        raw, elapsed = cache[hashlib.sha256(text.encode()).hexdigest()]
        case = labels[key]
        group = item["trial"], item["reader"], key
        refs = gold[key]
        if original and refs:
            refs = [refs[indices[group]]]
        indices[group] += 1
        rows = item["rows"]
        passed = item["margin"] > 0
        entry = dict(trial=item["trial"], reader=item["reader"], key=key, kind=case["kind"],
                     split=case.get("split"), question=item["question"], passed=passed,
                     retrieved=hits(refs, rows) == len(refs), seconds=elapsed, raw=raw["text"],
                     cpu_seconds=item["seconds"] if item.get("device", "cpu") == "cpu" else None)
        if args.stage == "answer":
            if args.reader == "tiny":
                number, invalid = gate[item["trial"], key, item["question"]]
                if not 0 <= number <= len(rows):
                    raise ValueError("out-of-range reviewer decision")
                entry.update(reader_passed=passed, passed=bool(number) and not invalid,
                             gate="qwen_all_check", gate_id=number, gate_invalid=invalid)
            entry.update(target=case["target"], refs=case["answers"], rows=rows,
                         supplemented=item.get("supplemented", False), finish=raw["finish_reason"],
                         citations=citations(raw, rows, refs))
        else:
            ids = decode(raw, len(rows), original)
            entry["reader_only"] = evaluate([item["number"]] if passed else [], rows, refs)
            entry["advised"] = evaluate(ids, rows, refs)
            entry["gated"] = evaluate(ids if passed else [], rows, refs)
        yield entry


def summarize(records):
    """In completed responses. Count whole cases, separating premise availability from simple lookups."""
    groups = defaultdict(list)
    for row in records:
        groups[row["trial"], row["reader"], row["key"]].append(row)
    counts = defaultdict(Counter)
    for (trial, reader, _), lines in groups.items():
        kind = lines[0]["kind"]
        category = "complex" if kind in COMPLEX else "missing" if kind in {"missing", "unanswerable"} else "direct"
        total = counts[trial, reader, category]
        total["n"] += 1
        total["open"] += all(r["passed"] for r in lines)
        if category != "missing":
            total["available"] += all(r["retrieved"] for r in lines)
        total["calls"] += sum(r["passed"] for r in lines)
        total["qwen_seconds"] += sum(r["seconds"] for r in lines if r["passed"])
        for method in ("reader_only", "advised", "gated"):
            total[method] += all(r[method]["correct"] for r in lines)
        total["invalid"] += any(r["gated"]["ids"] is None for r in lines)
        if category != "missing":
            total["covered"] += all(r["gated"]["found"] == r["gated"]["required"] for r in lines)
            total["blocked_available"] += all(r["retrieved"] for r in lines) and not all(r["passed"] for r in lines)
    return counts


def main():
    """In replay options. Save per-case diagnostics beside the local database and print paired totals."""
    args = arguments()
    records = list(results(args))
    with args.database.with_suffix(".jsonl").open("x") as out:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=out)
    if args.stage != "answer":
        for key, counts in summarize(records).items():
            print(*key, dict(counts))


if __name__ == "__main__":
    main()
