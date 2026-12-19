"""Freeze application retrieval for the three scaled note snapshots under the placement GPU guard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from scripts import benchmark_placement as placement
from scripts.benchmark_placement import bench, gpu
from scripts.evidence_trace import ranked
from scripts.prepare_note_vaults import SIZES

LABEL_SHA = "321100b3bf9b860ae27799b0f1b4fb994e5f0d3639609a0c65c8a5f83f18e5b3"


def fixture(root, size):
    """In generated snapshot. Out source texts and cases after checking file identities and labels."""
    folder = root / str(size)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    docs = {name: (folder / "vault" / name).read_text(encoding="utf8") for name in manifest}
    labels = (root / "questions.jsonl").read_bytes()
    if len(docs) != size or hashlib.sha256(labels).hexdigest() != LABEL_SHA:
        raise ValueError("Unexpected scaled input")
    if any(hashlib.sha256(text.encode()).hexdigest() != manifest[name] for name, text in docs.items()):
        raise ValueError("Changed note text")
    return docs, list(map(json.loads, labels.splitlines()))


def freeze(root, uuid, scratch, output):
    """In prepared snapshots. Save top eight actual application passages per question without generation."""
    from archivist._cuda import preload_cuda12
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    preload_cuda12()
    models = placement.Placement("switch", uuid)
    with models.retrieval, output.open("x") as out:
        models.retrieve_ready()
        bench.initialize_index_runtime(scratch / "torchinductor")
        for size in SIZES:
            docs, cases = fixture(root, size)
            files = [bench.IndexDocument(file=f, text=t, kind="note") for f, t in docs.items()]
            path = scratch / str(size)
            start = perf_counter()
            bench.rebuild_index(path, models.embedding, files, expected_marker=None)
            print("Indexed", size, perf_counter() - start, flush=True)
            with bench.open_index(path, models.embedding) as index:
                for case in cases:
                    start = perf_counter()
                    found = bench.search(case["question"], index, models.ranker, top_k=8)
                    record = dict(size=size, key=case["id"], question=case["question"],
                                  seconds=perf_counter() - start, rows=ranked(docs, found.passages))
                    print(json.dumps(record), file=out, flush=True)


def main():
    """In fixture directory and fresh output folder. Serialize GPU work and persist peak measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with bench.gpu_lock(), gpu.device() as nvml:
        placement.run("scaled", args.directory, nvml, worker_fn=freeze, workload=args.root)


if __name__ == "__main__":
    main()
