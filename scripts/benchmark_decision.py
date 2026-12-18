"""Replay frozen evidence with the independent Jev-style Qwen3.5 2B GGUF.

Run python -m scripts.benchmark_decision SOURCE_RUN [--dry-run | --resume RUN].
Index: group, DecisionScorer, prepare, worker, measure, main.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

from scripts import benchmark_evidence as study
from scripts import benchmark_gguf as bench
from scripts import decision_gguf as weights
from scripts import evidence_gpu as gpu
from scripts import evidence_pool as pool
from scripts import evidence_records as records
from scripts import evidence_select as selectors

CONFIG = "jev-style-2b"
FILE = weights.FILE



def group():
    """In installed benchmark profiles. Out matching resident group with a decision-only answer slot."""
    workload, candidates = study.profiles()["qwen35-2b"]
    embed, rank, original = candidates
    data = original.model_dump(mode="json")
    path = "gguf/" + FILE
    data["model"].update(id=CONFIG, label=FILE, license_url=weights.REPO, roles=["answer"], artifacts=[dict(
        path=path, url=f"{weights.REPO}/resolve/{weights.REV}/{weights.SOURCE}", size_bytes=1274388640,
        sha256="sha256:" + weights.OUTPUT_DIGEST)])
    roles = [r for r in data["profile"]["roles"] if r["role"] == "answer"]
    data["profile"].update(id=CONFIG, model_id=CONFIG, artifact_paths=[path], roles=roles)
    data["settings"]["model_path"] = path
    return workload.model_copy(update={"answer_profile_id": CONFIG}), (
        embed, rank, bench.Candidate.model_validate_json(json.dumps(data)))


class DecisionScorer:
    def __init__(self, llama):
        """In resident llama. Check both letter directions before accepting evidence scores."""
        self.llama = llama
        self.tokens = {}
        for label, letter in (("yes", b" A"), ("no", b" B")):
            token, = llama.tokenize(letter, add_bos=False)
            self.tokens[label] = token
        self.controls = [self.decide("The door is open.", f"Is the door {word}?")
                         for word in ("closed", "open")]
        if not self.controls[0]["margin"] < 0 < self.controls[1]["margin"]:
            raise ValueError("failed decision direction controls")

    def decide(self, state, question):
        """In state and binary question. Out raw option logits and margin using the trained format."""
        from llama_cpp import llama_get_logits_ith

        prompt = ("You are a decision function. Read the state, then answer the question by choosing "
                  f"exactly one option.\n\n[State]\n{state}\n\n[Question]\n{question}\n\n"
                  "[Options]\nA. yes\nB. no\n\nAnswer:").encode()
        ll = self.llama
        tokens = ll.tokenize(prompt, add_bos=False)
        if len(tokens) > 3584:
            raise ValueError("decision exceeds matched input budget")
        for label, letter in (("yes", b" A"), ("no", b" B")):
            if ll.tokenize(prompt + letter, add_bos=False) != tokens + [self.tokens[label]]:
                raise ValueError("decision token drift")
        ll.reset()
        ll.eval(tokens)
        logits = llama_get_logits_ith(ll.ctx, -1)
        yes, no = (float(logits[self.tokens[k]]) for k in ("yes", "no"))
        ll.reset()
        if not math.isfinite(yes - no):
            raise ValueError("non-finite decision score")
        return dict(tokens=len(tokens), yes=yes, no=no, margin=yes - no)

    def score(self, instruction):
        """In existing binary selector request. Preserve its wording while replacing the 0/1 template."""
        suffix = " Respond only 1 for yes or 0 for no."
        state, sep, question = instruction.removesuffix(suffix).rpartition("\n")
        if not sep or not instruction.endswith(suffix) or not question.endswith("?"):
            raise ValueError("unexpected binary selector format")
        return self.decide(state, question)


def prepare(source):
    """In original run. Out matched plan and validated snapshots, reading the source database read-only."""
    directory = study.run_path(source)
    raw = (directory / "manifest.json").read_bytes()
    original = json.loads(raw)
    sets = study.fixtures(original["pilot"])
    groups = {CONFIG: group()}
    plan = study.manifest(original["pilot"], sets, groups)
    for field in ("inputs", "limits", "schema", "repeat", "scripts", "top_k"):
        if original[field] != plan[field]:
            raise ValueError(f"source mismatch: {field}")
    if original["profiles"]["qwen35-2b"][:2] != plan["profiles"][CONFIG][:2]:
        raise ValueError("retrieval profiles differ")
    plan["work"] = [job for job in plan["work"] if job["method"] == "options"]
    plan["scripts"][Path(__file__).name] = bench.sha256(Path(__file__).read_bytes())
    plan["scripts"]["decision_gguf.py"] = bench.sha256(Path(weights.__file__).read_bytes())
    plan["conversion"] = dict(upstream_sha256=weights.DIGEST, local_sha256=weights.OUTPUT_DIGEST,
                              operation="exclude optional NextN predictor, keep original first-token weights")
    plan.update(source=source, prompt="Jev-style 2B yes/no v1", warmup="binary direction controls")
    uri = (directory / "results.sqlite3").as_uri()
    snapshots = {}
    with closing(sqlite3.connect(f"{uri}?mode=ro", uri=True)) as db:
        if db.execute("SELECT digest FROM identity").fetchall() != [(hashlib.sha256(raw).hexdigest(),)]:
            raise ValueError("source manifest mismatch")
        for data in sets.values():
            for qid, question in data.questions.items():
                frozen = records.frozen(db, qid)
                if frozen is None:
                    raise ValueError(f"source has no snapshot for {qid}")
                pool.replay(question, frozen, data.sources)
                snapshots[qid] = frozen
    plan["snapshot_digest"] = bench.sha256(json.dumps(snapshots, sort_keys=True).encode())
    return plan, groups, sets, snapshots


def worker(conn, resident_group, uuid, jobs, sources):
    """In frozen jobs. Send startup, decision and failure traces through the study's GPU monitor."""
    with conn, ExitStack() as stack:
        try:
            artifacts = tuple(a for c in resident_group[1] for a in c.model.artifacts)
            files = bench.verify_model_files(bench.model_store(), artifacts)
            with bench.worker_phase(conn, "load"):
                start = perf_counter_ns()
                _, llama = stack.enter_context(gpu.residents(resident_group, uuid, files))
                load = perf_counter_ns() - start
            with bench.worker_phase(conn, "warmup"):
                start = perf_counter_ns()
                scorer = DecisionScorer(llama)
                warmup = perf_counter_ns() - start
            for key, corpus in jobs:
                conn.send(("inputs", key[-1], None))
                trace = conn.recv()
                trace.update(cached=True, load_ns=load, warmup_ns=warmup)
                with bench.worker_phase(conn, "run"):
                    start = perf_counter_ns()
                    try:
                        selectors.select(key, trace["question"], sources[corpus], trace["pool"],
                                         None, scorer, trace)
                    except Exception as exc:
                        trace["error"] = repr(exc)
                    trace.update(tokens=scorer.tokens, elapsed_ns=perf_counter_ns() - start)
                conn.send((key, trace))
                if conn.recv() != "saved":
                    raise RuntimeError("lost checkpoint acknowledgement")
            stack.close()
            conn.send(None)
        except Exception as exc:
            conn.send(repr(exc))


def measure(db, nvml, resident_group, jobs, sources):
    """In checkpointed jobs. Enforce the same isolated GPU, timeout and peak cap as the original study."""
    sampler = gpu.idle(nvml)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    with parent, child:
        process = ctx.Process(target=worker, args=(child, resident_group, nvml.device.uuid, jobs, sources))
        process.start()
        child.close()
        try:
            gpu.monitor(db, parent, process.pid, sampler)
            process.join(10)
            if process.exitcode != 0:
                raise RuntimeError(f"decision worker exit status {process.exitcode}")
        finally:
            if process.is_alive():
                process.kill()
            process.join()


def main(argv=None):
    """In source run and optional replay ID. Write only to a separate run, rejecting drift on resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--resume")
    args = parser.parse_args(argv)
    plan, groups, sets, snapshots = prepare(args.source)
    errors = study.preflight(plan, groups)
    if errors:
        raise RuntimeError("\n".join(errors))
    print(f"{len(plan['work'])} trials from {len(snapshots)} questions, cap {bench.VRAM_CAP} bytes")
    if args.dry_run:
        return 0
    directory = study.run_path(args.resume or uuid4().hex)
    with bench.gpu_lock(), bench.open_nvml(plan["device"]["uuid"]) as nvml:
        connect = records.resume if args.resume else records.create
        with closing(connect(directory, plan)) as db:
            print(f"Run {directory.name}", flush=True)
            for qid, frozen in snapshots.items():
                saved = records.frozen(db, qid)
                if saved is None:
                    records.frozen(db, qid, frozen)
                elif frozen != saved:
                    raise ValueError(f"snapshot changed for {qid}")
            done = records.completed(db)
            jobs = [((CONFIG, "options", job["pass"], job["question_id"]), job["corpus"])
                    for job in plan["work"]]
            pending = [(key, name) for key, name in jobs if key not in done]
            if pending:
                measure(db, nvml, groups[CONFIG], pending, {k: v.sources for k, v in sets.items()})
    totals = records.summary(directory)["totals"]
    print(json.dumps(totals))
    return int(bool(totals["outstanding"]))


if __name__ == "__main__":
    raise SystemExit(main())
