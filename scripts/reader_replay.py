"""Replay paired reader suggestions through Qwen, sharing identical prompts within a stage.

Index: COMPLEX, scaled_prompt, records, supplement, requests, previous, generate, arguments.
"""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from scripts import benchmark_expanded_answers as replay
from scripts.benchmark_excerpts import prompt
from scripts.benchmark_notes import dataset
from scripts.compare_readers import MODELS, inputs
from scripts.freeze_scaled_search import fixture
from scripts.retrieval_scores import answer_key
from scripts.score_placement import hits
from scripts.score_excerpts import paired

COMPLEX = {"calculation", "projection", "inference", "synthesis"}


def scaled_prompt(item, answer=False):
    """In indexed passages and a fallible span. Out evidence-only prompt or separate short QA task."""
    context = "\n".join(f"[{i}] {row['text']}" for i, row in enumerate(item["rows"], 1))
    task = ("Select every excerpt needed to answer the question, including premises from separate notes. "
            "Return only the minimal list of excerpt numbers separated by commas. No explanation or answer.")
    if answer:
        task = ("Answer in one short sentence using only the notes. Combine facts and calculate as needed. "
                "Give the actual result, including surplus or shortfall when asked, and qualify projections. "
                "End with the supporting excerpt numbers in brackets, e.g. [2,4].")
    return ("<|im_start|>system\nUse only the exact event requested. A reader suggestion may be wrong. "
            f"{task} If information is missing return 0 alone.<|im_end|>\n"
            f"<|im_start|>user\n{context}\nReader suggestion: {item['hint']}\n"
            f"Question: {item['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def records(args, reader):
    """In a saved reader run. Reject missing, stale or mismatched rows before pairing outputs."""
    scaled = args.stage != "original"
    name = f"scaled-{reader}" if scaled else reader
    expected = inputs(args.directory, args.placement, args.root, scaled)
    with (args.directory / f"{name}.jsonl").open() as stream:
        for item, (trial, key, question, rows, _) in zip(map(json.loads, stream), expected, strict=True):
            if (item["trial"], item["key"], item["question"], item["rows"], item["reader"]) != (
                    trial, key, question, rows, reader):
                raise ValueError(f"Changed reader trace at {key}")
            yield item


def supplement(item, facts, docs):
    """In original ranked inputs. Append missing reference notes only in the labeled oracle control."""
    rows = item["rows"].copy()
    for refs in facts:
        if not hits([refs], rows):
            file = refs[0].file
            rows.append(dict(file=file, text=docs[file], start=0, end=len(docs[file])))
    return dict(item, rows=rows, supplemented=True) if len(rows) > len(item["rows"]) else None


def requests(args):
    """In selected stage. Yield paired suggestions. In QA mode include blocked cases for gate diagnostics."""
    docs, cases = fixture(args.root, 100) if args.stage == "answer" else ({}, [])
    gold = answer_key(cases, docs) if args.stage == "answer" else {}
    complex_keys = {case["id"] for case in cases if case["kind"] in COMPLEX}
    readers = [args.reader] if args.stage == "answer" else list(MODELS)
    for batch in zip(*(records(args, r) for r in readers), strict=True):
        for item in batch:
            if args.stage == "original":
                text = prompt(item["question"], item["rows"], item["hint"])
            elif args.stage == "answer" and item["key"] not in complex_keys:
                continue
            else:
                text = scaled_prompt(item, args.stage == "answer")
            yield item, text
            if args.stage == "answer":
                control = supplement(item, gold[item["key"]], docs)
                if control:
                    yield control, scaled_prompt(control, True)


def previous(args):
    """In original excerpt replay. Reuse the first identical greedy generation for matching prompt text."""
    cache = {}
    if args.stage == "original":
        with closing(sqlite3.connect(args.previous.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for item, _, advised in paired(db, args.placement, dataset()[0]):
                text = prompt(item["question"], item["rows"], item["hint"])
                cache.setdefault(hashlib.sha256(text.encode()).hexdigest(), advised)
    return cache


def generate(args):
    """In validated jobs. Checkpoint each new prompt once and resume by digest under the GPU guard."""
    with replay.LARGE_MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != replay.LARGE_SHA:
            raise ValueError("Changed Qwen weights")
    with closing(sqlite3.connect(args.database)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS outputs(id integer primary key, digest text unique, "
                   "spans text, response text, usage text, seconds real, peak integer)")
        known = set(previous(args))
        known.update(d for d, in db.execute("SELECT digest FROM outputs"))
        jobs, selections, hashes = [], {}, {}
        i = db.execute("SELECT coalesce(max(id),-1) FROM outputs").fetchone()[0]
        for item, text in requests(args):
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in known:
                continue
            known.add(digest)
            i += 1
            jobs.append((i, text))
            selections[i] = item
            hashes[i] = digest
        print("Pending", len(jobs), flush=True)
        if jobs:
            replay.generate(db, jobs, selections, hashes, replay.LARGE_MODEL)
        if set(hashes.values()) - {d for d, in db.execute("SELECT digest FROM outputs")}:
            raise ValueError("Incomplete generation")


def arguments():
    """In command line. Require an explicit reader choice before the separate complex-answer stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("original", "scaled", "answer"))
    parser.add_argument("database", type=Path)
    parser.add_argument("--reader", choices=MODELS)
    parser.add_argument("--directory", type=Path, default=Path("tests/tmp/readers"))
    parser.add_argument("--placement", type=Path, default=Path("tests/tmp/placement2"))
    parser.add_argument("--root", type=Path, default=Path("tests/tmp/scale-v1"))
    parser.add_argument("--previous", type=Path, default=Path("tests/tmp/excerpts2.sqlite3"))
    args = parser.parse_args()
    if (args.stage == "answer") != bool(args.reader):
        parser.error("--reader is required exclusively for answer runs")
    return args


if __name__ == "__main__":
    generate(arguments())
