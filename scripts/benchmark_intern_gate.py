"""Exercise release sync, real asks and forced reviewer swaps under the idle GPU monitor."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.benchmark_placement import bench, gpu, run


def smoke(arm, uuid, scratch, output):
    """Use only an ephemeral synthetic vault and freshly published index."""
    from archivist.engine import Engine
    from archivist.evidence import _shortlist
    from archivist.model_assembly import default_components

    root = scratch / "notes"
    root.mkdir()
    note = "On Saturday I hid the spare keys inside the blue teapot in the kitchen."
    (root / "keys.md").write_text(note + "\n")
    components = default_components(scratch)
    engine = Engine(components, data_dir=scratch)
    question = "Where did I hide the spare keys?"
    try:
        engine.sync(root)
        with output.open("x") as stream:
            for q in (question, "What is my dentist's phone number?", question):
                start = perf_counter()
                answer = engine.ask(root, q)
                elapsed = perf_counter() - start
                expected = "verified" if q == question else "not_found"
                if answer.status != expected or (q == question and answer.summary.strip() != note):
                    raise RuntimeError("unexpected synthetic answer")
                print(json.dumps(dict(status=answer.status, seconds=elapsed)), file=stream, flush=True)
            with components.models._manager.ask() as view:
                review = view.handle("answer")
                for _ in range(2):
                    start = perf_counter()
                    with review.wide() as llama:
                        ready = perf_counter()
                        ids = _shortlist(llama, question, (note, "I ate pizza."), "[1] blue teapot")
                        end = perf_counter()
                    restored = perf_counter()
                    margin = review.margin(f"Notes:\n{note}\nUser question: {question}")
                    if ids != [1] or margin <= 0:
                        raise RuntimeError("unexpected reviewer result")
                    print(json.dumps(dict(to_qwen=ready-start, shortlist=end-ready, to_intern=restored-end,
                                          check=perf_counter()-restored, margin=margin)), file=stream, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    with bench.gpu_lock(), gpu.device() as device:
        run("intern-gate", directory, device, worker_fn=smoke)
