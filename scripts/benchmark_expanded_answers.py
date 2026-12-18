"""Generate answers from the expanded offline retrieval study.

Index: prompt, worker, monitor, generate, main.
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
from scripts.retrieval_variants import excerpt

MODEL = Path("models/gguf/Qwen3.5-2B-Q4_K_M.gguf")
SHA = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"


def prompt(question, rows, docs):
    """In one question and source spans. Out a Qwen prompt without labels or other questions."""
    context = "\n".join(f"[{j}] {excerpt(docs, s)}" for j, s in enumerate(rows, 1))
    return ("<|im_start|>system\nUse only the numbered excerpts. Answer each question in order on its own line. "
            "Copy the shortest exact answer phrase from the evidence, followed by its excerpt number in brackets. "
            "If the evidence does not answer the question, write UNKNOWN alone. No explanation.<|im_end|>\n"
            f"<|im_start|>user\n{context}\nQuestions:\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def worker(pipe, jobs):
    """In sealed prompts. Send outputs and timings over IPC, refusing CPU fallback."""
    from archivist._cuda import preload_cuda12

    preload_cuda12()
    import llama_cpp

    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("CUDA unavailable")
    with closing(llama_cpp.Llama(model_path=str(MODEL), n_gpu_layers=-1, n_ctx=6144,
                                 n_batch=1024, n_ubatch=512, verbose=False)) as model:
        pipe.send(None)
        for i, text in jobs:
            t = time.perf_counter()
            if len(model.tokenize(text.encode(), special=True)) + 80 > 6144:
                raise ValueError(f"Prompt too large for case {i}")
            out = model.create_completion(text, temperature=0, max_tokens=80,
                                          stop=["<|im_end|>", "<|endoftext|>"], seed=42)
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


def generate(db, jobs, selections, hashes):
    """In pending jobs and their identities. Isolate CUDA, save each response and release the lock."""
    ctx = multiprocessing.get_context("spawn")
    with bench.gpu_lock(), gpu.device() as nvml:
        sampler = gpu.idle(nvml)
        reader, writer = ctx.Pipe(False)
        proc = ctx.Process(target=worker, args=(writer, jobs))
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
    """In local files. Validate model and coverage before loading CUDA. Resume matching prompts only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Use the 3,900-byte comparison arm")
    compact = parser.parse_args().compact
    database = "compact.sqlite3" if compact else "answers.sqlite3"
    with MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Answer model mismatch")
    docs, cases = dataset()
    with closing(sqlite3.connect(ROOT / "retrieval.sqlite3")) as source:
        selections = dict(evidence(source, docs, cases, MiniLM(ROOT.parent / "round3"), compact=compact))
    with closing(sqlite3.connect(ROOT / database)) as db:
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
            generate(db, jobs, selections, hashes)
        if db.execute("SELECT COUNT(*) FROM outputs").fetchone()[0] != len(cases):
            raise RuntimeError("Incomplete generation")
        print(f"All {len(cases)} answers saved")


if __name__ == "__main__":
    main()
