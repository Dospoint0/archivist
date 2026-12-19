"""Paired reader-only votes with optional independent binary vetoes on proposed passages.

Index: proposals, votes, score, main.
"""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from scripts.compare_readers import MODELS
from scripts.reader_replay import COMPLEX
from scripts.freeze_scaled_search import fixture


def proposals(directory):
    """In scored replay results. Yield paired single-passage proposals without any Qwen decisions."""
    for stage in ("original", "scaled"):
        with (directory / f"{stage}.jsonl").open() as stream:
            records = iter(map(json.loads, stream))
            for first in records:
                batch = [first, next(records), next(records)]
                if first["trial"] in (2, 3):
                    continue
                key = first["trial"], first["key"], first["question"]
                if any((r["trial"], r["key"], r["question"]) != key for r in batch):
                    raise ValueError("Unpaired questions")
                choices = {r["reader"]: r["reader_only"] for r in batch}
                if set(choices) != set(MODELS):
                    raise ValueError("Missing reader")
                yield key, choices, first["kind"], first["retrieved"]


def votes(ids):
    """In one ID or zero per reader. Yield raw, unanimous pair, veto and majority decisions."""
    yield from ids.items()
    for a, b in combinations(ids, 2):
        yield f"{a}+{b}", ids[a] if ids[a] == ids[b] else 0
    yield "tiny_gate_deberta", ids["deberta"] if ids["tiny"] else 0
    winner, count = Counter(ids.values()).most_common(1)[0]
    yield "majority", winner if count >= 2 else 0


def score(directory, decisions=None, *, keys=None):
    """In paired outcomes. Require correct sources on every line and separate missing-case declines."""
    cases = defaultdict(list)
    for (trial, key, question), choices, kind, available in proposals(directory):
        if keys is not None and key not in keys:
            continue
        ids = {m: v["ids"][0] if v["ids"] else 0 for m, v in choices.items()}
        missing = not choices["mini"]["required"]
        correct = {ids[m] for m, v in choices.items() if v["correct"]}
        metric = "declines" if missing else "direct"
        if kind in COMPLEX:
            metric = "open_available" if available else "open_incomplete"
        methods = dict(votes(ids))
        if decisions is not None:
            enough = decisions[trial, key, question, 0]
            for m, number in ids.items():
                keep = number and decisions[trial, key, question, number]
                methods[f"{m}_decision"] = number if keep else 0
                methods[f"{m}_pool"] = number if enough else 0
            methods["tiny_gate_deberta_decision"] = methods["deberta_decision"] if ids["tiny"] else 0
            methods["agreement_or_decision"] = methods["tiny+deberta"] or methods["tiny_gate_deberta_decision"]
            # Count full-pool admission separately since it selects no passage.
            if missing or kind in COMPLEX:
                methods["pool_only"] = int(enough)
        for name, number in methods.items():
            success = number == 0 if missing else number in correct
            if kind in COMPLEX:
                success = number != 0
            cases[trial, key, name, metric].append(success)
    totals = defaultdict(Counter)
    for (trial, key, name, metric), lines in cases.items():
        totals[trial, name][metric] += all(lines)
    return totals


def main():
    """In replay directory and optional decision records. Print complete answers and correct declines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--validation", type=Path, help="Scaled fixture root for validation only")
    args = parser.parse_args()
    decisions = None
    if args.decisions:
        rows = map(json.loads, args.decisions.read_text().splitlines())
        decisions = {tuple(r["key"]): r["margin"] > 0 for r in rows}
    keys = None
    if args.validation:
        _, cases = fixture(args.validation, 100)
        keys = {c["id"] for c in cases if c["split"] == "validation"}
    for key, counts in score(args.directory, decisions, keys=keys).items():
        print(*key, counts.get("direct", "-"), counts["declines"], counts["open_available"], counts["open_incomplete"])


if __name__ == "__main__":
    main()
