"""Score the local expanded study and export question-level review data.

Index: tokens, overlap, contains_phrase, responses, score, review, paired, main.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import string
from collections import Counter
from contextlib import closing
from statistics import mean

from scripts.benchmark_expanded import coverage
from scripts.benchmark_expanded_answers import paths, prompt
from scripts.expanded_questions import dataset
from scripts.retrieval_variants import Span, excerpt


def tokens(text):
    """In raw text. Out SQuAD-style tokens ignoring English articles, ASCII punctuation and case."""
    clean = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def overlap(predicted, gold):
    """In two token lists. Out multiset F1 with explicit empty handling."""
    if not predicted or not gold:
        return float(predicted == gold)
    common = sum((Counter(predicted) & Counter(gold)).values())
    return 2 * common / (len(predicted) + len(gold))


def contains_phrase(predicted, gold):
    """In normalized tokens. Out contiguous inclusion without implying that the response is true."""
    return bool(gold) and any(predicted[i:i + len(gold)] == gold
                              for i in range(len(predicted) - len(gold) + 1))


def responses(text):
    """In model text. Out ordered phrases and citation IDs, joining standalone citation lines."""
    joined = re.sub(r"\n\s*(?=\[\d+\])", " ", text.strip())
    return [(re.sub(r"\[\d+\]", "", line).strip(),
             [int(x) for x in re.findall(r"\[(\d+)\]", line)])
            for line in joined.splitlines() if line.strip()]


def score(case, rows, docs, text):
    """In labels and model text. Out strict case metrics and fact credit for offline review."""
    answers = responses(text)
    unknown = text.strip() == "UNKNOWN"
    if not case["f"]:
        return dict(exact=unknown, f1=float(unknown), unknown=unknown)
    correct, partial, cited, refs = [], [], [], []
    full = tokens(" ".join(phrase for phrase, _ in answers))
    for j, fact in enumerate(case["f"]):
        raw = [docs[case["file"]][x:y] for x, y in fact]
        refs.append(raw)
        phrase, ids = answers[j] if j < len(answers) else ("", [])
        predicted = tokens(phrase)
        correct.append(bool(phrase) and predicted in [tokens(s) for s in raw])
        partial.append(max(overlap(predicted, tokens(s)) for s in raw) if phrase else 0)
        cited.append(bool(phrase) and len(ids) == 1 and 1 <= ids[0] <= len(rows) and
                     any(rows[ids[0]-1].file == case["file"] and rows[ids[0]-1].start <= x
                         and y <= rows[ids[0]-1].end for x, y in fact))
    count_ok = len(answers) == len(refs)
    return dict(exact=count_ok and all(correct), f1=mean(partial) if len(answers) <= len(refs) else 0,
                unknown=unknown, cited=count_ok and all(cited), refs=refs,
                includes=all(any(contains_phrase(full, tokens(s)) for s in fact) for fact in refs))


def review(db, docs, cases, *, compact=False):
    """In completed checkpoints. Yield auditable metrics after validating hashes and evidence."""
    if db.execute("SELECT COUNT(*) FROM outputs").fetchone()[0] != len(cases):
        raise ValueError("Incomplete run")
    for i, digest, raw, output, usage, seconds, peak in db.execute("SELECT * FROM outputs ORDER BY id"):
        if not 0 <= i < len(cases):
            raise ValueError(f"Unexpected case {i}")
        case = cases[i]
        rows = [Span(*s) for s in json.loads(raw)]
        data = prompt(case["q"], rows, docs).encode()
        size = sum(len(excerpt(docs, s).encode()) for s in rows)
        if size > (3900 if compact else 11700) or len(rows) > 16:
            raise ValueError(f"Over budget for case {i}")
        if hashlib.sha256(data).hexdigest() != digest or (not compact and not all(coverage(case, rows))):
            raise ValueError(f"Evidence or prompt mismatch for case {i}")
        answer = json.loads(output)
        yield dict(id=i, file=case["file"], split=case["split"], question=case["q"],
                   covered=all(coverage(case, rows)), facts=len(case["f"]), spans=rows, seconds=seconds, peak=peak,
                   size=size,
                   **json.loads(usage), **answer, **score(case, rows, docs, answer["text"]))


def paired(control, replay):
    """In matched reviews. Out gains and losses, rejecting mismatched evidence or prompt lengths."""
    counts = Counter()
    for old, new in zip(control, replay, strict=True):
        if any(old[k] != new[k] for k in ("id", "spans", "prompt_tokens")):
            raise ValueError(f"Unmatched replay at case {old['id']}")
        if not old["facts"]:
            metrics = {"abstain": (old["unknown"], new["unknown"])}
        else:
            metrics = {"exact": (old["exact"], new["exact"]),
                       "both": (old["exact"] and old["cited"], new["exact"] and new["cited"])}
            if old["facts"] == 2:
                metrics["pair"] = metrics["exact"]
        for key, (before, after) in metrics.items():
            if before != after:
                counts[key + (" gained" if after else " lost")] += 1
    return counts


def main():
    """In the selected model and arm DB. Write review JSONL and print grouped totals including abstentions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Score the 3,900-byte comparison arm")
    parser.add_argument("--4b", dest="large", action="store_true", help="Score frozen 4B replay")
    args = parser.parse_args()
    compact = args.compact
    database, export = paths(compact, args.large)
    fixtures = dataset()
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        results = list(review(db, *fixtures, compact=compact))
    if args.large:
        baseline, _ = paths(compact, False)
        with closing(sqlite3.connect(baseline.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            print("vs 2B", paired(review(db, *fixtures, compact=compact), results))
    with export.open("w", encoding="utf-8") as out:
        for row in results:
            print(json.dumps(row, ensure_ascii=False), file=out)
    for label, group in {
        "all": results, "answerable": [r for r in results if r["facts"]],
        "pairs": [r for r in results if r["facts"] == 2],
        "books": [r for r in results if r["file"].isdigit()],
        "negatives": [r for r in results if not r["facts"]],
    }.items():
        print(label, len(group), "exact", sum(r["exact"] for r in group),
              "F1", round(mean(r["f1"] for r in group), 4),
              "unknown", sum(r["unknown"] for r in group),
              "includes", sum(r.get("includes", False) for r in group),
              "cited", sum(r.get("cited", False) for r in group),
              "both", sum(r["exact"] and r.get("cited", False) for r in group))
    print("peak", max(r["peak"] for r in results), "seconds", sum(r["seconds"] for r in results),
          "mean bytes", mean(r["size"] for r in results), "mean tokens", mean(r["prompt_tokens"] for r in results),
          "finish", Counter(r["finish_reason"] for r in results))


if __name__ == "__main__":
    main()
