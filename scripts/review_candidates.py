"""Run binary checks on previously proposed passages without generating natural-language answers.

Index: trials, candidates, load, decide, run, main.
"""
import argparse
import hashlib
import json
from contextlib import closing, contextmanager
from pathlib import Path
from time import perf_counter

from scripts import benchmark_placement as placement
from scripts import decision_gguf
from scripts.benchmark_decision import DecisionScorer
from scripts.benchmark_expanded_answers import LARGE_MODEL, LARGE_SHA
from scripts.compare_readers import MODELS
from scripts.evidence_select import BinaryScorer

QUESTION = ("Does the note directly support an answer to the requested detail for the exact "
            "event or subject? A related topic is insufficient.")
INTERN = "Intern-Decision-4B-Q4_K_M.gguf"
DIGEST = "3c3be9bd66008743fc24a763f28e2de51fb2417d2e4406ae59a3015ec7eaeaab"


def trials(directory):
    """In scored and raw replays. Yield matched source rows and proposals for each original ranked or scaled line."""
    def records(path):
        """In saved file. Stream records to keep the paired study bounded in host memory."""
        with path.open() as stream:
            yield from map(json.loads, stream)

    for prefix, name in [("", "original"), ("scaled-", "scaled")]:
        scored = records(directory / f"{name}.jsonl")
        streams = [records(directory / f"{prefix}{m}.jsonl") for m in MODELS]
        for batch in zip(*streams, strict=True):
            refs = [next(scored) for _ in batch]
            item = batch[0]
            key = item["trial"], item["key"], item["question"]
            readers, advised = {}, {}
            for m, r, s in zip(MODELS, batch, refs, strict=True):
                if any((x["trial"], x["key"], x["question"], x["reader"]) != (*key, m) for x in (r, s)):
                    raise ValueError("Unpaired trace")
                if r["rows"] != item["rows"] or (r["margin"] > 0) != s["passed"]:
                    raise ValueError("Changed passages")
                readers[m] = r["number"] if r["margin"] > 0 else 0
                if s["reader_only"]["ids"] != ([readers[m]] if readers[m] else []):
                    raise ValueError("Changed suggestion")
                advised[m] = s["advised"]["ids"]
            if key[0] not in (2, 3):
                yield key, item["rows"], readers, advised
        if next(scored, None) is not None:
            raise ValueError("Extra saved outputs")


def candidates(readers, advised):
    """In positive reader and selector IDs. Return each distinct candidate once, excluding declines."""
    return sorted((set(readers.values()) | set(advised["tiny"] or []) | set(advised["deberta"] or [])) - {0})


@contextmanager
def load(directory, model, timings=None):
    """In model name. Verify weights and allocate exactly one CUDA model, closing before a swap."""
    from archivist._cuda import preload_cuda12
    preload_cuda12()
    import llama_cpp

    path, digest = {"qwen": (LARGE_MODEL, LARGE_SHA),
                    "jev": (Path("models/gguf") / decision_gguf.FILE, decision_gguf.OUTPUT_DIGEST),
                    "intern": (directory / INTERN, DIGEST)}[model]
    start = perf_counter()
    with path.open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected {model} weights")
    verified = perf_counter()
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("CUDA unavailable")
    with closing(llama_cpp.Llama(model_path=str(path), n_gpu_layers=-1, n_ctx=4096, verbose=False)) as ll:
        loaded = perf_counter()
        if model == "intern":
            from scripts.intern_decision import InternScorer
            scorer = InternScorer(ll, directory / "intern")
        else:
            scorer = BinaryScorer(ll) if model == "qwen" else DecisionScorer(ll)
        if timings is not None:
            timings.update(verify=verified-start, model_load=loaded-verified, controls=perf_counter()-loaded)
        yield scorer


def decide(scorer, question, text):
    """In one proposed passage. Compare positive and negative logits on the same support question."""
    state = f"Notes:\n{text}\nUser question: {question}"
    if isinstance(scorer, BinaryScorer):
        return scorer.score(f"{state}\n{QUESTION} Respond only 1 for yes or 0 for no.")
    return scorer.decide(state, QUESTION)


def run(args, uuid, scratch, output):
    """In frozen inputs. Persist per-candidate judgments, reusing earlier identical Jev decisions."""
    known = set()
    if args.model == "jev":
        with (args.directory / "decisions.jsonl").open() as stream:
            known = {tuple(row["key"]) for row in map(json.loads, stream)}
    with load(args.directory, args.model) as scorer, output.open("x") as stream:
        print("Controls", scorer.controls, flush=True)
        for i, (key, rows, readers, advised) in enumerate(trials(args.directory)):
            for number in candidates(readers, advised):
                if (*key, number) in known:
                    continue
                text = rows[number - 1]["text"]
                start = perf_counter()
                result = decide(scorer, key[2], text)
                print(json.dumps(dict(key=(*key, number), seconds=perf_counter()-start, **result)),
                      file=stream, flush=True)
            if i % 50 == 0:
                print("Line", i, flush=True)


def main():
    """In local results folder and model. Run guarded binary replay with separate peak telemetry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", choices=("jev", "qwen", "intern"))
    args = parser.parse_args()
    with placement.bench.gpu_lock(), placement.gpu.device() as nvml:
        placement.run(f"review-{args.model}", args.directory, nvml, worker_fn=run, workload=args)


if __name__ == "__main__":
    main()
