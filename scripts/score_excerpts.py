"""Score saved excerpt selectors and export unmodified indexed passages.

Index: select, paired, score_line, report, main.
"""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from scripts.benchmark_excerpts import inputs, prompt
from scripts.benchmark_notes import dataset
from scripts.score_placement import hits

METHODS = ("reader", "qwen", "hard", "confidence", "adjudicate",
           "hard_adjudicate", "confidence_adjudicate")


def select(method, item, plain, advised, *, brackets=False):
    """In paired calls. Out selected number, call count and summed stage seconds. None means invalid."""
    margin = item["margin"]
    cost = item["seconds"]
    if method == "reader":
        return (item["number"] if margin > 0 else 0), 0, cost
    gate = method.removesuffix("_adjudicate")
    if (gate == "hard" and margin <= 0) or (gate == "confidence" and margin <= -2):
        return 0, 0, cost
    answer, seconds = advised if method.endswith("adjudicate") else plain
    text = answer["text"].strip()
    if brackets and text in {f"[{i}]" for i in range(1, len(item["rows"]) + 1)}:
        text = text[1:-1]
    valid = answer["finish_reason"] == "stop" and text in {str(i) for i in range(len(item["rows"]) + 1)}
    return int(text) if valid else None, 1, seconds + (0 if method == "qwen" else cost)


def paired(db, placement, docs):
    """In checkpoints and source run. Yield validated line pairs, rejecting missing or changed prompts."""
    rows = iter(db.execute("SELECT id,digest,spans,response,seconds FROM outputs ORDER BY id"))
    for i, (trial, key, question, candidates) in enumerate(inputs(placement, docs)):
        calls = []
        for advised in (False, True):
            record = next(rows, None)
            if record is None:
                raise ValueError("Incomplete generation")
            index, digest, data, answer, seconds = record
            item = json.loads(data)
            text = prompt(question, candidates, item["hint"] if advised else None)
            if (index != 2*i + advised or item.pop("advised") != advised
                    or (item["trial"], item["key"], item["question"], item["rows"])
                    != (trial, key, question, candidates)
                    or hashlib.sha256(text.encode()).hexdigest() != digest):
                raise ValueError(f"Changed input at {index}")
            if not advised:
                first = item
            elif item != first:
                raise ValueError(f"Unmatched reader proposal at {index}")
            calls.append((json.loads(answer), seconds))
        yield item, *calls
    if next(rows, None) is not None:
        raise ValueError("Extra responses")


def score_line(number, rows, refs):
    """In decoded ID and reference alternatives. Out unchanged source row and line-level correctness."""
    row = rows[number - 1] if number else None
    correct = bool(row and hits([refs], [row])) if refs else number == 0
    return row, correct


def report(db, placement, output, *, brackets=False):
    """In completed pairs. Export one JSON record per method and case and return whole-case totals."""
    docs, cases, gold = dataset()
    calls = paired(db, placement, docs)
    totals = defaultdict(Counter)
    for trial in (1, 2, 3):
        for case in cases:
            facts = gold[case["id"]] or [[]]
            pairs = [next(calls) for _ in facts]
            if any(item["key"] != case["id"] or item["trial"] != trial for item, *_ in pairs):
                raise ValueError("Case order changed")
            for method in METHODS:
                counts = totals[trial, method]
                lines = []
                for (item, plain, advised), refs in zip(pairs, facts, strict=True):
                    number, used, seconds = select(method, item, plain, advised, brackets=brackets)
                    row, correct = score_line(number, item["rows"], refs)
                    lines.append(dict(question=item["question"], number=number, excerpt=row, correct=correct))
                    counts["seconds"] += seconds
                    counts["calls"] += used
                    counts["invalid"] += number is None
                    counts["wrong_excerpt"] += bool(row and not correct)
                    counts["facts"] += bool(refs and correct)
                    counts["missed_by_decline"] += bool(refs and number == 0)
                counts[case["kind"]] += all(line["correct"] for line in lines)
                print(json.dumps(dict(trial=trial, method=method, id=case["id"], lines=lines),
                                 ensure_ascii=False), file=output)
    if next(calls, None) is not None:
        raise ValueError("Unexpected extra line")
    return totals


def main():
    """In placement, read-only SQLite and new export path. Print totals and sampled peak bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brackets", action="store_true", help="Accept a single bracketed positive ID too")
    parser.add_argument("placement", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        with args.export.open("x", encoding="utf8") as output:
            for key, counts in report(db, args.placement, output, brackets=args.brackets).items():
                print(*key, dict(counts))
        print("Peak bytes", db.execute("SELECT max(peak) FROM outputs").fetchone()[0])


if __name__ == "__main__":
    main()
