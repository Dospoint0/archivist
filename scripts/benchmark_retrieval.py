"""Run from repository root with .venv/bin/python -m scripts.benchmark_retrieval.

Index: encode, load, identity, checkpoint, export, evaluate, run, main.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter_ns

from scripts import benchmark_evidence as study
from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu
from scripts.retrieval_jina import native_log, resident, rerank
from scripts.retrieval_scores import answer_key, measure, summarize
from scripts.retrieval_variants import excerpt, span, trials

SOURCE = "b90e09ad618b4106a7aa1b462429732f"
OUTPUT = study.RUNS.parent / "retrieval"


def encode(value):
    """In result or config. Out stable JSON, rejecting invalid numeric results."""
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def load(source, sets):
    """In evidence directory and pinned corpora. Out validated read-only inputs or error on drift."""
    payload = (source / "manifest.json").read_bytes()
    plan = json.loads(payload)
    if plan["schema"] != 2 or plan["inputs"] != {k: v.hashes for k, v in sets.items()}:
        raise ValueError("Expected frozen D85 and Babbage inputs")
    digest = hashlib.sha256(payload).hexdigest()
    with closing(sqlite3.connect((source / "results.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT digest FROM identity").fetchall() != [(digest,)]:
            raise ValueError("Source manifest mismatch")
        snapshots = {i: json.loads(raw) for i, raw in db.execute("SELECT question_id,snapshot FROM inputs")}
    if snapshots.keys() != {i for data in sets.values() for i in data.questions}:
        raise ValueError("Incomplete source run")
    for data in sets.values():
        for i, question in data.questions.items():
            snapshot = snapshots[i]
            if snapshot["question"] != question:
                raise ValueError(f"Changed question {i}")
            for row in snapshot["ranked"] + snapshot["pool"]:
                if row["text"] != excerpt(data.sources, span(row)):
                    raise ValueError(f"Changed source text {i}")
            for row in snapshot["windows"] + snapshot["unscored"]:
                r = span(row)
                if not any(p["file"] == r.file and p["start"] <= r.start < r.end <= p["end"]
                           for p in snapshot["ranked"]):
                    raise ValueError(f"Window outside retrieval {i}")
    return plan, digest, snapshots


def identity(source, digest, snapshots, plan, candidate, nvml):
    """In immutable inputs and environment. Out deterministic restart identity for this experiment."""
    files = ("benchmark_retrieval", "retrieval_variants", "retrieval_jina", "retrieval_scores",
             "benchmark_evidence", "benchmark_gguf", "evidence_pool", "evidence_gpu")
    runtime = bench.runtime_identity().model_dump(mode="json")
    if candidate:
        if any(candidate.model_dump(mode="json") not in group for group in plan["profiles"].values()):
            raise ValueError("Frozen Jina profile differs")
        for field in ("packages", "llama_shared_libraries"):
            if runtime[field] != plan["runtime"][field]:
                raise ValueError(f"Cannot mix frozen Jina scores with changed {field}")
        bench.verify_model_files(bench.model_store(), candidate.model.artifacts)
    return dict(source=source.name, manifest_sha256=digest, snapshots=bench.sha256(encode(snapshots).encode()),
                scripts={f: bench.sha256(Path(__file__).with_name(f + ".py").read_bytes()) for f in files},
                runtime=runtime, gpu=nvml.device.model_dump(mode="json") if nvml else None,
                profile=candidate.model_dump(mode="json") if candidate else None)


def checkpoint(db, config):
    """In result database and config. Out completed IDs. Bind restarts to the original methods and data."""
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, config TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO identity VALUES(1,?)", (encode(config),))
        if db.execute("SELECT config FROM identity").fetchone()[0] != encode(config):
            raise ValueError("Run identity mismatch")
        db.execute("CREATE TABLE IF NOT EXISTS results (qid TEXT PRIMARY KEY, trace TEXT NOT NULL)")
    return {row[0] for row in db.execute("SELECT qid FROM results")}


def export(db, directory, total):
    """In committed question traces. Write reviewable CSV and completion state even for partial runs."""
    rows = []
    count = 0
    for qid, raw in db.execute("SELECT qid,trace FROM results ORDER BY qid"):
        trace = json.loads(raw)
        count += 1
        for t in trace["trials"]:
            rows.append((trace["corpus"], t["stage"], t["method"], t["metrics"]))
    summary = summarize(rows)
    if summary:
        with (directory / "summary.tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
        (directory / "summary.tmp").replace(directory / "summary.csv")
    (directory / "status.tmp").write_text(encode(dict(completed=count, total=total)))
    (directory / "status.tmp").replace(directory / "status.json")


def evaluate(snapshot, sources, facts, corpus, models):
    """In one frozen question. Out auditable per-method offsets and offline scores, no generation."""
    start = perf_counter_ns()
    scores, computed = rerank(snapshot, sources, *models) if models else (None, 0)
    reranked = perf_counter_ns()
    outputs = list(trials(snapshot, sources, scores))
    finished = perf_counter_ns()
    return dict(corpus=corpus, question=snapshot["question"], new_pairs=computed,
                rerank_ns=reranked - start if models else 0, variants_ns=finished - reranked,
                memory=models[1].finish().model_dump(mode="json") if models else None,
                scores=list(scores.items()) if scores is not None else None,
                trials=[dict(stage=stage, method=name, spans=rows, metrics=measure(rows, facts, sources))
                        for stage, name, rows in outputs])


def run(directory, config, sets, snapshots, candidate, nvml, evaluator=evaluate):
    """In validated workload. Commit all alternatives together per question and resume missing IDs."""
    keys = {}
    for name, data in sets.items():
        root = study.CHALLENGE if name == "babbage" else bench.FIXTURE
        questions = map(json.loads, (root / "questions.jsonl").read_bytes().splitlines())
        keys.update(answer_key(questions, data.sources))
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "results.sqlite3")) as db:
        done = checkpoint(db, config)
        (directory / "manifest.json").write_text(encode(config))
        (directory / "answer-key.json").write_text(encode(keys))
        total = len(snapshots)
        print(f"{directory} | {len(done)}/{total} saved", flush=True)
        try:
            if len(done) == total:
                return
            with (
                native_log(directory / "jina.log") if candidate else nullcontext(),
                resident(candidate, nvml) if candidate else nullcontext() as models,
            ):
                for name, data in sets.items():
                    for qid in data.questions:
                        if qid in done:
                            continue
                        print(f"[{len(done)+1}/{total}] {qid}", end=" ", flush=True)
                        trace = evaluator(snapshots[qid], data.sources, keys[qid], name, models)
                        with db:
                            db.execute("INSERT INTO results VALUES(?,?)", (qid, encode(trace)))
                        done.add(qid)
                        print(f"saved | {trace['new_pairs']} new Jina pairs", flush=True)
                        if len(done) % 10 == 0:
                            export(db, directory, total)
        finally:
            export(db, directory, total)


def main(evaluator=evaluate, extra_scripts=()):
    """In CLI flags and study evaluator. Bind additional method files to the run. Repeating the command resumes the same experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--cpu-only", action="store_true", help="separate replay without fresh Jina scoring")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and environment without loading weights")
    args = parser.parse_args()
    source = study.run_path(args.source)
    sets = study.fixtures(False)
    plan, digest, snapshots = load(source, sets)
    candidate = None if args.cpu_only else bench.load_candidates()["jina-tiny"]
    with bench.gpu_lock() if candidate else nullcontext(), gpu.device() if candidate else nullcontext() as nvml:
        config = identity(source, digest, snapshots, plan, candidate, nvml)
        for script in extra_scripts:
            config["scripts"][script] = bench.sha256(Path(__file__).with_name(script + ".py").read_bytes())
        directory = OUTPUT / hashlib.sha256(encode(config).encode()).hexdigest()[:20]
        if args.dry_run:
            if nvml:
                gpu.idle(nvml)
                if ctypes.CDLL("libcuda.so.1").cuInit(0):
                    raise RuntimeError("Cannot initialize CUDA")
            print(f"{len(snapshots)} questions | {directory}")
            return
        run(directory, config, sets, snapshots, candidate, nvml, evaluator)
        print(f"Complete | {directory / 'summary.csv'}")


if __name__ == "__main__":
    main()
