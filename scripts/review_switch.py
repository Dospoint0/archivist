"""Measure actual serial handoffs between Qwen 4B and one binary reviewer on a fixed proposal."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts import benchmark_placement as placement
from scripts.review_candidates import decide, load, trials


def measure(args, uuid, scratch, output):
    """In a model pair. Time checked close, reload, direction checks and one inference in each direction."""
    key, rows, _, _ = next(trials(args.directory))
    release = 0
    with output.open("x") as stream:
        for name in ("qwen", args.model, "qwen", args.model, "qwen"):
            timings = {}
            start = perf_counter()
            with load(args.directory, name, timings) as scorer:
                ready = perf_counter()
                result = decide(scorer, key[2], rows[0]["text"])
                done = perf_counter()
            end = perf_counter()
            print(json.dumps(dict(model=name, load=ready-start, release_previous=release,
                                  decision=done-ready, ready=ready-start+release, **timings, **result)), file=stream, flush=True)
            release = end-done


def main():
    """In result folder and reviewer. Run sequentially with the benchmark memory guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", choices=("jev", "intern"))
    parser.add_argument("--tag", default="timed", choices=["timed", "repeat"])
    args = parser.parse_args()
    with placement.bench.gpu_lock(), placement.gpu.device() as nvml:
        placement.run(f"switch-{args.model}-{args.tag}", args.directory, nvml, worker_fn=measure, workload=args)


if __name__ == "__main__":
    main()
