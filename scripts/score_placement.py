"""Report matched time and quality from benchmark_placement traces, offline."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from scripts import benchmark_placement as study
from scripts.retrieval_scores import answer_key
from scripts.retrieval_variants import span


def references():
    """In frozen fixtures. Out exact per-question reference spans without changing evaluation inputs."""
    books = study.bench.load_suite(2)
    docs = {doc.file: doc.text for doc in books.documents}
    return {**answer_key([q.model_dump() for q in books.questions], docs), **study.dataset()[2]}


def hits(facts, rows):
    """In reference alternatives and retrieved or accepted rows. Count full span matches in the right file."""
    spans = [span(row) for row in rows]
    return sum(any(s.file == r.file and s.start <= r.start and s.end >= r.end
                   for s in spans for r in alternatives) for alternatives in facts)


def summary(rows, gold):
    """In matched trials. Out stage seconds and outcomes, distinguishing empty results from explicit refusals."""
    counts = Counter()
    for row in rows:
        facts = gold[row["id"]]
        counts["facts"] += len(facts)
        counts["retrieved"] += hits(facts, row["ranked"])
        counts["verified_claims"] += len(row["final"]["claims"])
        counts["retried"] += row["retried"]
        counts[("positive_" if facts else "negative_") + row["outcome"]] += 1
        if facts and hits(facts, row["quotes"]) == len(facts):
            counts["complete"] += 1
    times = {key: mean(row[key] for row in rows)
             for key in ("search", "to_answer", "draft", "response", "restore", "cycle")}
    return dict(n=len(rows), **counts, **times, median_response=median(r["response"] for r in rows))


def read(directory, arm):
    """In one arm. Out complete ordered traces and observed peak or raise on missing, noisy or mismatched runs."""
    raw = json.loads((directory / f"{arm}-memory.json").read_bytes())
    fields = {k: raw[k] for k in study.bench.Memory.model_fields}
    memory = study.bench.Memory.model_validate_json(json.dumps(fields))
    peak = memory.attributable_observed_peak
    if memory.problems or not peak or peak > study.bench.VRAM_CAP:
        raise ValueError(f"invalid measurements for {arm}")
    rows = [json.loads(line) for line in (directory / f"{arm}.jsonl").read_text().splitlines()]
    expected = [(name, qid, q) for name, _, jobs in study.inputs() for qid, q in jobs]
    if [(r["suite"], r["id"], r["question"]) for r in rows] != expected:
        raise ValueError(f"incomplete or mismatched {arm} workload")
    return rows, peak


def main():
    """In directory containing three completed runs. Print independent suite and pooled metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    gold = references()
    for arm in study.ARMS:
        rows, peak = read(args.directory, arm)
        print(arm, peak)
        for name in ("books", "notes", "all"):
            group = [r for r in rows if name == "all" or r["suite"] == name]
            print(name, json.dumps(summary(group, gold)))


if __name__ == "__main__":
    main()
