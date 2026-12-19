"""Replay indexed personal-note excerpts through MiniLM and Qwen 4B.

Index: prompt, inputs, proposals, generate, main.
"""
import argparse
import hashlib
import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from scripts import benchmark_expanded_answers as replay
from scripts.benchmark_notes import dataset
from scripts.benchmark_reader import FILES, ROOT, extract
from scripts.retrieval_variants import excerpt, span
from scripts.score_placement import read


def prompt(question, rows, hint=None):
    """In indexed passages and optional reader proposal. Out selection prompt without gold labels."""
    context = "\n".join(f"[{i}] {row['text']}" for i, row in enumerate(rows, 1))
    advice = "" if hint is None else f"\nFallible reader suggestion (verify independently): {hint}"
    return ("<|im_start|>system\nChoose the single excerpt that directly answers the question. "
            "Check all details, including names, dates and qualifiers. A related topic is insufficient. "
            "Return only its number, or 0 if none answers it. No explanation.<|im_end|>\n"
            f"<|im_start|>user\n{context}{advice}\nQuestion: {question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def inputs(directory, docs):
    """In validated CPU placement run and notes. Yield matched passes, rejecting source drift."""
    runs, _ = read(directory, "cpu")
    rng = random.Random(42)
    for trial in (1, 2, 3):
        for case in runs:
            if case["suite"] != "notes":
                continue
            rows = case["ranked"].copy()
            if len(rows) != 8 or any(excerpt(docs, span(r)) != r["text"] for r in rows):
                raise ValueError(f"Changed passages for {case['id']}")
            if trial == 3:
                rng.shuffle(rows)
            for line in case["question"].splitlines():
                yield trial, case["id"], line, rows


def proposals(directory, docs):
    """In frozen cases. Yield timed CPU predictions with source coordinates or fail on weight drift."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    folder = ROOT / "reader"
    for name, digest in FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed reader file {name}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(folder, local_files_only=True).cpu().eval()
    with torch.inference_mode():
        for trial, key, question, rows in inputs(directory, docs):
            start = perf_counter()
            margin, number, x, y = extract(question, list(map(span, rows)), docs, tokenizer, model)
            elapsed = perf_counter() - start
            phrase = docs[rows[number-1]["file"]][x:y]
            hint = f"[{number}] {phrase}" if margin > 0 else "no answer"
            yield dict(trial=trial, key=key, question=question, rows=rows, margin=margin,
                       number=number, hint=hint, seconds=elapsed, start=x, end=y)


def generate(directory, db):
    """In frozen run and fresh database. Save paired prompts and monitored generations once per line."""
    with replay.LARGE_MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != replay.LARGE_SHA:
            raise ValueError("Changed Qwen weights")
    db.execute("CREATE TABLE outputs(id integer primary key, digest text, spans text, "
               "response text, usage text, seconds real, peak integer)")
    jobs, selections, hashes = [], {}, {}
    for item in proposals(directory, dataset()[0]):
        for hint in (None, item["hint"]):
            i = len(jobs)
            text = prompt(item["question"], item["rows"], hint)
            jobs.append((i, text))
            selections[i] = dict(item, advised=hint is not None)
            hashes[i] = hashlib.sha256(text.encode()).hexdigest()
    replay.generate(db, jobs, selections, hashes, replay.LARGE_MODEL)
    if db.execute("SELECT count(*) FROM outputs").fetchone()[0] != len(jobs):
        raise ValueError("Incomplete replay")


def main():
    """In placement directory and new output path. Run a guarded benchmark with per-call checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with closing(sqlite3.connect(args.output)) as db:
        generate(args.placement, db)


if __name__ == "__main__":
    main()
