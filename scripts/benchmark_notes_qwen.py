"""Standalone short answers on the same top BM25 note per question line as MiniLM."""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from scripts import benchmark_expanded_answers as replay
from scripts.benchmark_notes import dataset
from scripts.retrieval_variants import Span, bm25
from scripts.score_expanded import score


def prompts(docs, cases):
    """In vault and questions. Out ordered line jobs with no reference information in prompts."""
    items = [Span(name, 0, len(text)) for name, text in docs.items()]
    for case in cases:
        for question in case["question"].splitlines():
            ranked, _ = bm25(question, items, docs)
            yield ranked[:1], replay.prompt(question, ranked[:1], docs)


def report(db, cases, gold, docs):
    """In completed responses and gold. Out all-parts exact and cited totals plus explicit abstentions."""
    rows = iter(db.execute("SELECT spans,response FROM outputs ORDER BY id"))
    counts = Counter()
    for case in cases:
        hits = []
        for refs in gold[case["id"]] or [[]]:
            spans, response = next(rows)
            text = json.loads(response)["text"]
            evidence = [Span(*s) for s in json.loads(spans)]
            if refs:
                ref, = refs
                label = dict(file=ref.file, f=[[(ref.start, ref.end)]])
                result = score(label, evidence, docs, text)
                hits.append(result["exact"] and result["cited"])
            else:
                hits.append(text.strip() == "UNKNOWN")
                counts["unknown_with_citation"] += text.strip() == "UNKNOWN [1]"
        counts[case["kind"]] += all(hits)
    if next(rows, None) is not None:
        raise ValueError("extra note responses")
    return counts


def main():
    """In empty results path. Verify both weights and save fresh SQLite predictions under the GPU guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    docs, cases, gold = dataset()
    jobs, selections, hashes = [], {}, {}
    for i, (evidence, text) in enumerate(prompts(docs, cases)):
        jobs.append((i, text))
        selections[i] = evidence
        hashes[i] = hashlib.sha256(text.encode()).hexdigest()
    for model, sha in [(replay.MODEL, replay.SHA), (replay.LARGE_MODEL, replay.LARGE_SHA)]:
        with model.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError("Answer model mismatch")
        with closing(sqlite3.connect(args.directory / f"{model.stem}.sqlite3")) as db:
            db.execute("CREATE TABLE outputs(id integer primary key, digest text, spans text, "
                       "response text, usage text, seconds real, peak integer)")
            replay.generate(db, jobs, selections, hashes, model)
            print(model.stem, report(db, cases, gold, docs),
                  db.execute("SELECT sum(seconds),max(peak) FROM outputs").fetchone(), flush=True)


if __name__ == "__main__":
    main()
