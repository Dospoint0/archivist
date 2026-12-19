"""Test the pinned binary decision model on proposed passages and full candidate sets."""
import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from time import perf_counter

from scripts import benchmark_placement as placement
from scripts import decision_gguf as weights
from scripts.benchmark_decision import DecisionScorer
from scripts.compare_readers import MODELS


def jobs(directory):
    """In paired reader traces. Yield shared proposals and full evidence once each without reference labels."""
    for prefix in ("", "scaled-"):
        traces = [map(json.loads, (directory / f"{prefix}{m}.jsonl").read_text().splitlines()) for m in MODELS]
        for batch in zip(*traces, strict=True):
            first = batch[0]
            if first["trial"] in (2, 3):
                continue
            key = first["trial"], first["key"], first["question"]
            if any((x["trial"], x["key"], x["question"]) != key or x["rows"] != first["rows"] for x in batch):
                raise ValueError("Unmatched proposals")
            rows = first["rows"]
            for number in sorted({x["number"] for x in batch if x["margin"] > 0}):
                yield (*key, number), rows[number - 1]["text"]
            yield (*key, 0), "\n\n".join(row["text"] for row in rows)


def evaluate(directory, uuid, scratch, output):
    """In local jobs and guarded device. Record checked yes/no logit margins and decision latency."""
    from archivist._cuda import preload_cuda12
    preload_cuda12()
    import llama_cpp

    path = Path("models/gguf") / weights.FILE
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != weights.OUTPUT_DIGEST:
            raise ValueError("Changed decision weights")
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("CUDA unavailable")
    with closing(llama_cpp.Llama(model_path=str(path), n_gpu_layers=-1, n_ctx=4096, verbose=False)) as model:
        scorer = DecisionScorer(model)
        print("Controls", scorer.controls, flush=True)
        with output.open("x") as stream:
            for i, (key, text) in enumerate(jobs(directory)):
                state = f"Notes:\n{text}\nUser question: {key[2]}"
                query = ("Does the note directly support an answer to the requested detail for the exact "
                         "event or subject? A related topic is insufficient." if key[-1] else
                         "Do the notes contain sufficient evidence to answer the entire user question "
                         "for the exact event or subject, allowing calculation but no guessing?")
                started = perf_counter()
                result = scorer.decide(state, query)
                print(json.dumps(dict(key=key, seconds=perf_counter()-started, **result)), file=stream, flush=True)
                if i % 100 == 0:
                    print(i, flush=True)


def main():
    """In fresh run directory. Guard decision inference with the same lock and 4 GB monitor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with placement.bench.gpu_lock(), placement.gpu.device() as nvml:
        placement.run("decisions", args.directory, nvml, worker_fn=evaluate, workload=args.directory)


if __name__ == "__main__":
    main()
