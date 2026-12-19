"""Generate answers from the expanded offline retrieval study.

Index: paths, frozen, prompt, worker, monitor, generate, main.
"""
import argparse
import hashlib
import json
import multiprocessing
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu
from scripts.benchmark_expanded import MiniLM, coverage, evidence
from scripts.expanded_questions import ROOT, dataset
from scripts.retrieval_variants import Span, excerpt

MODEL = Path("models/gguf/Qwen3.5-2B-Q4_K_M.gguf")
SHA = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
LARGE_MODEL = MODEL.with_name("Qwen3.5-4B-Q4_K_M.gguf")
LARGE_SHA = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
LOAD = dict(n_gpu_layers=-1, n_ctx=6144, n_batch=1024, n_ubatch=512)
DECODE = dict(temperature=0, max_tokens=80, stop=["<|im_end|>", "<|endoftext|>"], seed=42)


def paths(compact, large):
    """In arm and model. Out checkpoint and review paths, preserving original 2B names."""
    if not large:
        if compact:
            return ROOT / "compact.sqlite3", ROOT / "compact.jsonl"
        return ROOT / "answers.sqlite3", ROOT / "review.jsonl"
    arm = "compact" if compact else "wide"
    config = json.dumps([LARGE_SHA, LOAD, DECODE, arm], sort_keys=True)
    stem = f"4b-{arm}-{hashlib.sha256(config.encode()).hexdigest()}"
    return ROOT / f"{stem}.sqlite3", ROOT / f"{stem}.jsonl"


def frozen(compact, docs, cases):
    """In study arm and fixtures. Out original evidence and longest case, rejecting drift before CUDA."""
    baseline, _ = paths(compact, False)
    selections, lengths = {}, {}
    with closing(sqlite3.connect(baseline.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        for i, digest, raw, usage in source.execute("SELECT id,digest,spans,usage FROM outputs ORDER BY id"):
            if not 0 <= i < len(cases):
                raise ValueError(f"Unexpected case {i}")
            rows = [Span(*row) for row in json.loads(raw)]
            text = prompt(cases[i]["q"], rows, docs)
            if hashlib.sha256(text.encode()).hexdigest() != digest:
                raise ValueError(f"Baseline prompt mismatch for case {i}")
            selections[i] = rows
            lengths[i] = json.loads(usage)["prompt_tokens"]
    if set(selections) != set(range(len(cases))):
        raise ValueError("Incomplete baseline")
    return selections, max(lengths, key=lengths.get)


def prompt(question, rows, docs):
    """In one question and source spans. Out a Qwen prompt without labels or other questions."""
    context = "\n".join(f"[{j}] {excerpt(docs, s)}" for j, s in enumerate(rows, 1))
    return ("<|im_start|>system\nUse only the numbered excerpts. Answer each question in order on its own line. "
            "Copy the shortest exact answer phrase from the evidence, followed by its excerpt number in brackets. "
            "If the evidence does not answer the question, write UNKNOWN alone. No explanation.<|im_end|>\n"
            f"<|im_start|>user\n{context}\nQuestions:\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def worker(pipe, jobs, model_path):
    """In sealed prompts and verified weights. Send outputs and timings over IPC, refusing CPU fallback."""
    from archivist._cuda import preload_cuda12

    preload_cuda12()
    import llama_cpp

    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("CUDA unavailable")
    with closing(llama_cpp.Llama(model_path=str(model_path), **LOAD, verbose=False)) as model:
        pipe.send(None)
        for i, text in jobs:
            t = time.perf_counter()
            if len(model.tokenize(text.encode(), special=True)) + DECODE["max_tokens"] > LOAD["n_ctx"]:
                raise ValueError(f"Prompt too large for case {i}")
            out = model.create_completion(text, **DECODE)
            pipe.send((i, out["choices"][0], out["usage"], time.perf_counter() - t))


def monitor(reader, proc, sampler):
    """In live worker and baseline. Yield each answer with cumulative guarded peak, failing on stalls."""
    phase = "load"
    deadline = time.monotonic() + 120
    while proc.is_alive() or reader.poll():
        if time.monotonic() > deadline:
            raise TimeoutError("No generation progress for 120 seconds")
        sampler.observe(phase, proc.pid)
        gpu.guard(sampler)
        if not reader.poll(bench.SAMPLE_SECONDS):
            continue
        try:
            result = reader.recv()
        except EOFError:
            break
        deadline = time.monotonic() + 120
        if result is None:
            phase = "run"
            continue
        memory = sampler.finish()
        if not memory.peak_process_bytes:
            raise RuntimeError("Missing worker GPU measurements")
        yield result, memory.attributable_observed_peak


def generate(db, jobs, selections, hashes, model_path):
    """In pending jobs, identities and model path. Isolate CUDA, save each response and release the lock."""
    ctx = multiprocessing.get_context("spawn")
    with bench.gpu_lock(), gpu.device() as nvml:
        sampler = gpu.idle(nvml)
        reader, writer = ctx.Pipe(False)
        proc = ctx.Process(target=worker, args=(writer, jobs, model_path))
        proc.start()
        writer.close()
        try:
            for (i, answer, usage, seconds), peak in monitor(reader, proc, sampler):
                with db:
                    db.execute("INSERT INTO outputs VALUES(?,?,?,?,?,?,?)",
                               (i, hashes[i], json.dumps(selections[i]), json.dumps(answer),
                                json.dumps(usage), seconds, peak))
                print(f"Case {i} saved in {seconds:.2f}s, peak {peak} bytes", flush=True)
            proc.join(10)
            if proc.exitcode != 0:
                raise RuntimeError(f"Generation worker failed with status {proc.exitcode}")
        finally:
            reader.close()
            if proc.is_alive():
                proc.terminate()
            proc.join()


def main():
    """In model and arm flags. Validate weights, resume matching prompts and checkpoint outside pilots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Use the 3,900-byte comparison arm")
    parser.add_argument("--4b", dest="large", action="store_true", help="Replay frozen 2B prompts with 4B")
    parser.add_argument("--pilot", action="store_true", help="Check longest 4B prompt in memory only")
    args = parser.parse_args()
    if args.pilot and not args.large:
        parser.error("--pilot requires --4b")
    compact = args.compact
    database, _ = paths(compact, args.large)
    model_path, sha = (LARGE_MODEL, LARGE_SHA) if args.large else (MODEL, SHA)
    with model_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError("Answer model mismatch")
    docs, cases = dataset()
    if args.large:
        selections, longest = frozen(compact, docs, cases)
        if args.pilot:
            selections = {longest: selections[longest]}
    else:
        uri = (ROOT / "retrieval.sqlite3").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as source:
            selections = dict(evidence(source, docs, cases, MiniLM(ROOT.parent / "round3"), compact=compact))
    with closing(sqlite3.connect(":memory:" if args.pilot else database)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS outputs(id integer primary key, digest text, spans text, "
                   "response text, usage text, seconds real, peak integer)")
        done = dict(db.execute("SELECT id,digest FROM outputs"))
        hashes, jobs = {}, []
        for i, rows in selections.items():
            if not compact and not all(coverage(cases[i], rows)):
                raise ValueError(f"Missing reference for case {i}")
            text = prompt(cases[i]["q"], rows, docs)
            hashes[i] = hashlib.sha256(text.encode()).hexdigest()
            if i not in done:
                jobs.append((i, text))
            elif done[i] != hashes[i]:
                raise ValueError(f"Changed prompt for case {i}")
        if jobs:
            generate(db, jobs, selections, hashes, model_path)
        if db.execute("SELECT COUNT(*) FROM outputs").fetchone()[0] != len(selections):
            raise RuntimeError("Incomplete generation")
        print(f"All {len(selections)} answers saved")


if __name__ == "__main__":
    main()
