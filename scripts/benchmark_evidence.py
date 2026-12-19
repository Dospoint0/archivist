"""Unattended local evidence study. Run from the repository root.

Index: Corpus, corpus, fixtures (label isolation), profiles, manifest, preflight
(reproducibility), run_path, execute, main (checkpointed CLI).
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

if __name__ == "__main__" or not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu
from scripts import evidence_records as records
from scripts import evidence_pool as pool
from scripts import evidence_select as selectors

RUNS = bench.ROOT / "tests/tmp/evidence"
CHALLENGE = bench.FIXTURE.parent / "evaluation-challenge"
CONFIGS = ("qwen35-08b", "qwen35-2b")
PINS = {
    "d85": (bench.SNAPSHOT, "sha256:50d38f6e2b46588122f6704ffe3a58b7c4697a62da0aee0ca1ba0b7876c8722a"),
    "babbage": ("sha256:d7c353618b6539c1f723e29e865b3aca1dc81e10ae46ec1edf7c9b8a8bc30638",
                "sha256:1a85cfc8c9a641afda8df1d83b834c42346d75c20de91df532901bdd879b4164"),
}


@dataclass
class Corpus:
    sources: dict[str, str]
    questions: dict[str, str]
    groups: dict[str, dict]
    hashes: dict[str, str]


def corpus(name, sources, raw):
    """In: decoded files and JSONL. Out: pinned inputs with grouping labels isolated, or error on drift."""
    rows = "".join(f"{hashlib.sha256(text.encode()).hexdigest()}  {file}\n"
                   for file, text in sorted(sources.items()))
    hashes = dict(snapshot=bench.sha256(rows.encode()), questions=bench.sha256(raw))
    if name in PINS and tuple(hashes.values()) != PINS[name]:
        raise ValueError(f"{name} fixture differs from frozen study")
    labels = [json.loads(line) for line in raw.splitlines()]
    return Corpus(sources, {q["id"]: q["question"] for q in labels},
                  {q["id"]: dict(book=q["book"], kind=q["kind"]) for q in labels}, hashes)


def fixtures(pilot):
    """In: mode. Out: separate indexes' inputs, reading only development tables for pilots."""
    if pilot:
        section = (CHALLENGE / "README.md").read_text().split("### Development only")[1].split("### Offline")[0]
        notes, questions = section.split("| Development question")
        sources = {f"{name}.md": text for name, text in re.findall(r"^\| ([A-E]) \| (.+) \|$", notes, re.M)}
        prompts = re.findall(r"^\| ([^|]+\?) \|", questions, re.M)
        if len(sources) != 5 or len(prompts) != 5:
            raise ValueError("development tables changed")
        raw = "\n".join(json.dumps(dict(id=f"dev-{i}", question=q, book="notes", kind="development"))
                        for i, q in enumerate(prompts, 1))
        return {"development": corpus("development", sources, raw.encode())}

    suite = bench.load_suite(None)
    sources = {doc.file: doc.text for doc in suite.documents}
    vault = CHALLENGE / "vault"
    chapters = {}
    for i in range(1, 36):
        file = f"babbage/chapter-{i:02}.md"
        path = vault / file
        if path.resolve(strict=True) != path:
            raise ValueError(f"unexpected fixture link {file}")
        chapters[file] = path.read_bytes().decode()
    return {"d85": corpus("d85", sources, (bench.FIXTURE / "questions.jsonl").read_bytes()),
            "babbage": corpus("babbage", chapters, (CHALLENGE / "questions.jsonl").read_bytes())}


def profiles():
    """In: local GGUF catalog. Out: matched extractive groups with the smoke-tested retrieval profiles."""
    catalog = bench.load_candidates()
    groups = {}
    for config in CONFIGS:
        workload = bench.AnswerGroup(embedding_profile_id="qwen3-embedding-ctx1024-in480",
                                     reranker_profile_id="jina-tiny", answer_profile_id=config,
                                     support_check=False)
        groups[config] = workload, bench.selected_candidates(workload, catalog)
    return groups


def manifest(pilot, sets, groups):
    """In: exact inputs. Out: deterministic resume identity and ordered plan, excluding raw answer keys."""
    def git(*args):
        """In: git arguments. Out: checkout bytes for revision and change identity. Fail on Git errors."""
        return subprocess.check_output(["git", *args], cwd=bench.ROOT)

    files = ["benchmark_evidence.py", "evidence_gpu.py", "evidence_records.py", "evidence_trace.py",
             "evidence_pool.py", "evidence_select.py"]
    return dict(
        schema=records.SCHEMA, pilot=pilot, revision=git("rev-parse", "HEAD").decode().strip(),
        changes=git("status", "--porcelain", "-uno").decode().splitlines(),
        diff=bench.sha256(git("diff", "--binary", "HEAD")),
        scripts={f: bench.sha256(Path(__file__).with_name(f).read_bytes()) for f in files},
        runtime=bench.runtime_identity().model_dump(mode="json"),
        inputs={name: data.hashes for name, data in sets.items()},
        profiles={c: [p.model_dump(mode="json") for p in candidates] for c, (_, candidates) in groups.items()},
        warmup="index build, binary controls and one draft: Who booked Blue for Tuesday?",
        prompt="answer.py extractive v1, Qwen IDs and binary v1",
        limits=dict(bytes=pool.MAX_BYTES, items=pool.MAX_ITEMS, windows=pool.MAX_WINDOWS,
                    window_bytes=pool.WINDOW_BYTES, chosen=selectors.CAP),
        score_minimum=dict(top=selectors.MIN_TOP, item=selectors.MIN_ITEM),
        temperature=0, seed=0, top_k=bench.RETRIEVAL_K,
        repeat="frozen retrieval, passes 1/2 unchanged, pass 3 SHA256(qid:id) for ids/options only",
        work=[{"config": config, "method": method, "pass": n, "corpus": name,
               "question_id": qid, **group}
              for config in groups for name, data in sets.items()
              for n in range(1, 2 if pilot else 4) for qid, group in data.groups.items()
              for method in selectors.METHODS])


def preflight(plan, groups):
    """In: planned profiles. Out: missing prerequisites. Inspect local weights and record the sole GPU."""
    errors = []
    runtime = plan["runtime"]
    if runtime["packages"]["llama-cpp-python"] != "0.3.19" or not runtime["llama_shared_libraries"]:
        errors.append("need native CUDA llama-cpp-python 0.3.19")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        errors.append("unset CUDA_VISIBLE_DEVICES")
    artifacts = {a.path: a for _, candidates in groups.values() for c in candidates for a in c.model.artifacts}
    for artifact in artifacts.values():
        try:
            bench.verify_model_files(bench.model_store(), (artifact,))
        except Exception as exc:
            errors.append(f"{artifact.path}: {exc}")
    try:
        with bench.gpu_lock(), gpu.device() as nvml:
            plan["device"] = nvml.device.model_dump(mode="json")
            gpu.idle(nvml)
            # NVML enumeration alone can succeed in a sandbox with no CUDA access.
            status = ctypes.CDLL("libcuda.so.1").cuInit(0)
            if status:
                errors.append(f"CUDA driver initialization failed (cuInit status {status})")
    except Exception as exc:
        errors.append(str(exc))
    return errors


def run_path(run_id):
    """In: local ID. Out: confined path, rejecting traversal and symlinked runs."""
    path = RUNS / run_id
    if not re.fullmatch("[a-f0-9]{32}", run_id) or path.resolve() != path:
        raise ValueError("invalid evidence run ID or directory")
    return path


def execute(directory, plan, sets, groups, resume):
    """In: validated plan. Out: remaining count. Commit sequential traces and refresh even after interruption."""
    with bench.gpu_lock(), bench.open_nvml(plan["device"]["uuid"]) as nvml:
        gpu.idle(nvml)
        connect = records.resume if resume else records.create
        with closing(connect(directory, plan)) as db:
            print(f"Run {directory.name}", flush=True)
            done = records.completed(db)
            try:
                for config, group in groups.items():
                    jobs = {}
                    for item in plan["work"]:
                        key = (item["config"], item["method"], item["pass"], item["question_id"])
                        if key[0] == config and key not in done:
                            name = item["corpus"]
                            jobs.setdefault(name, []).append((key, sets[name].questions[key[-1]]))
                    if jobs:
                        gpu.run(db, nvml, group, jobs, {k: sets[k].sources for k in jobs})
            finally:
                totals = records.summary(directory)["totals"]
                print(json.dumps(totals))
            return int(bool(totals["outstanding"]))


def main(argv=None):
    """In: CLI options. Out: process status. Offline commands need only existing records."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--resume", metavar="RUN_ID")
    mode.add_argument("--summary", metavar="RUN_ID")
    mode.add_argument("--lookup", nargs=5, metavar=("RUN_ID", "CONFIG", "METHOD", "PASS", "QUESTION"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and (args.lookup or args.summary or args.resume):
        parser.error("--dry-run plans new runs only")
    if args.lookup:
        run, config, method, number, question = args.lookup
        result = records.lookup(run_path(run), (config, method, int(number), question))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if args.summary:
        print(json.dumps(records.summary(run_path(args.summary)), indent=2))
        return 0
    directory = run_path(args.resume or uuid4().hex)
    pilot = json.loads((directory / "manifest.json").read_bytes())["pilot"] if args.resume else args.pilot
    sets, groups = fixtures(pilot), profiles()
    plan = manifest(pilot, sets, groups)
    errors = preflight(plan, groups)
    if args.dry_run:
        print(json.dumps(dict(questions=len(plan["work"]), corpora=plan["inputs"], methods=selectors.METHODS,
                              configs=list(groups), passes=1 if pilot else 3, errors=errors,
                              files=sorted({"models/" + a.path for _, cs in groups.values() for c in cs for a in c.model.artifacts}),
                              device=plan.get("device")), indent=2))
        return int(bool(errors))
    if errors:
        raise RuntimeError("\n".join(errors))
    return execute(directory, plan, sets, groups, args.resume)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        sys.exit(f"Evidence benchmark failed: {error}")
