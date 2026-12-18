"""Replay the selected CPU retrieval method on expanded questions.

Index: candidates, retrieve, select, coverage, evidence, main.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from scripts.benchmark_context import MiniLM, widen
from scripts.expanded_questions import DIGEST, ROOT, dataset
from scripts.retrieval_variants import Span, bm25, pack


def candidates(key, text):
    """In one full source. Out overlapping book slices or article paragraphs with original offsets."""
    if key.isdigit():
        return [Span(key, i, min(len(text), i + 750)) for i in range(0, len(text), 500)]
    return [Span(key, *m.span()) for m in re.finditer(r".+?(?=\n\n)", text, re.S)]


def retrieve(question, key, docs, model):
    """In unlabeled query and document. Out reranked candidates interleaved across subquestions."""
    pool = candidates(key, docs[key])
    lexical = bm25(question, pool, docs)[0][:32]
    parts = question.split("\n")
    if len(parts) == 1:
        return model.rank(question, lexical, docs)[0]
    lists = [bm25(part, pool, docs)[0][:24] for part in parts]
    extra = [item for row in zip(*lists) for item in row]
    inputs = list(dict.fromkeys(lexical + extra))
    ranked = [model.rank(part, inputs, docs)[0] for part in parts]
    return list(dict.fromkeys(item for row in zip(*ranked) for item in row))


def select(ranked, docs, margin=32, budget=11700):
    """In descending relevance order. Out at most 16 merged spans within the raw UTF-8 cap."""
    return pack(widen(ranked, docs, margin) + ranked, docs, "merge", budget=budget)


def coverage(case, rows):
    """In a labeled case and spans. Out one boolean per fact, accepting any annotated alternative."""
    return [any(s.file == case["file"] and s.start <= x and y <= s.end
                for s in rows for x, y in fact) for fact in case["f"]]


def evidence(db, docs, cases, model, *, compact=False):
    """In a checkpoint and frozen inputs. Yield selections, committing each new ranking before use."""
    identity = hashlib.sha256(json.dumps([DIGEST, model.identity], sort_keys=True).encode())
    for name in ("benchmark_expanded", "benchmark_context", "retrieval_variants"):
        identity.update(Path(__file__).with_name(name + ".py").read_bytes())
    run = identity.hexdigest()
    db.execute("CREATE TABLE IF NOT EXISTS ranks(run, id, ranking, seconds, PRIMARY KEY(run,id))")
    for i, case in enumerate(cases):
        saved = db.execute("SELECT ranking FROM ranks WHERE run=? AND id=?", (run, i)).fetchone()
        if saved:
            ranked = [Span(*s) for s in json.loads(saved[0])]
        else:
            t = perf_counter()
            ranked = retrieve(case["q"], case["file"], docs, model)
            with db:
                db.execute("INSERT INTO ranks VALUES(?,?,?,?)",
                           (run, i, json.dumps(ranked), perf_counter() - t))
        yield i, select(ranked, docs, 0, 3900) if compact else select(ranked, docs)


def main():
    """In local study files. Run or resume CPU retrieval and report cumulative coverage."""
    docs, cases = dataset()
    model = MiniLM(ROOT.parent / "round3")
    complete = positive = found = total = 0
    with closing(sqlite3.connect(ROOT / "retrieval.sqlite3")) as db:
        for i, rows in evidence(db, docs, cases, model):
            hits = coverage(cases[i], rows)
            if hits:
                positive += 1
                complete += all(hits)
                found += sum(hits)
                total += len(hits)
            print(f"{i+1}/{len(cases)} complete {complete}/{positive} facts {found}/{total}", flush=True)


if __name__ == "__main__":
    main()
