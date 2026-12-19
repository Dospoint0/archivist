"""Collect extractive reader proposals for the old and scaled vault trials.

Index: MODELS, load, inputs, collect, accelerate, main.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from scripts import benchmark_excerpts as original
from scripts.benchmark_notes import dataset
from scripts.benchmark_reader import FILES, ROOT, extract
from scripts import benchmark_placement as placement
from scripts.freeze_scaled_search import fixture
from scripts.prepare_note_vaults import SIZES
from scripts.retrieval_variants import excerpt, span

MODELS = {
    "mini": ("reader", None),
    "tiny": ("tinyroberta-squad2", "c54e35e8f7fbe06b20fb2baac9a877b68cc0d76e7821aa0ecf5fd6f4786b2d47"),
    "deberta": ("deberta-v3-base-squad2", "8e0488bd7d1f6fb71d0b1e93b6c0314648e68649f920cf4929635d664e391939"),
}


def load(directory, reader):
    """In local reader identity. Verify files before loading the four-thread CPU model and tokenizer."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    name, expected = MODELS[reader]
    folder = (directory if expected else ROOT) / name
    hashes = {}
    for path in sorted(folder.iterdir()):
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    checksum = "".join(f"{digest}  {file}\n" for file, digest in hashes.items())
    if (expected and hashlib.sha256(checksum.encode()).hexdigest() != expected) or (not expected and hashes != FILES):
        raise ValueError(f"Reader file mismatch for {name}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(folder, local_files_only=True).cpu().eval()
    return tokenizer, model


def inputs(directory, placement, root, scaled):
    """In frozen source paths. Yield original per-line or scaled whole questions with validated passages."""
    if not scaled:
        docs = dataset()[0]
        for trial, key, question, rows in original.inputs(placement, docs):
            yield trial, key, question, rows, docs
        return
    with (directory / "search/scaled.jsonl").open() as records:
        for size in SIZES:
            docs, cases = fixture(root, size)
            for case in cases:
                item = json.loads(records.readline())
                rows = item["rows"]
                if (item["size"], item["key"], item["question"]) != (size, case["id"], case["question"]):
                    raise ValueError("Mismatched retrieval trace")
                if len(rows) != 8 or any(excerpt(docs, span(r)) != r["text"] for r in rows):
                    raise ValueError("Invalid passages")
                yield size, case["id"], case["question"], rows, docs
        if records.readline():
            raise ValueError("Extra retrieval records")


def collect(args):
    """In reader and run. Write timed span proposals including numeric margins for paired gate replay."""
    import torch

    tokenizer, model = load(args.directory, args.reader)
    if args.gpu:
        model.to("cuda")

    def forward(**batch):
        """In tokenized tensors. Match the independently loaded device for offline quality runs."""
        return model(**{k: v.to(model.device) for k, v in batch.items()})

    jobs = inputs(args.directory, args.placement, args.root, args.scaled)
    if args.validation_only:
        _, cases = fixture(args.root, 100)
        validation = {c["id"] for c in cases if c["split"] == "validation"}
        jobs = (job for job in jobs if job[1] in validation)
    with torch.inference_mode(), args.output.open("x") as out:
        for i, (trial, key, question, rows, docs) in enumerate(jobs):
            if args.ranked_only and trial != 1:
                break
            start = perf_counter()
            margin, number, x, y = extract(question, list(map(span, rows)), docs, tokenizer, forward)
            elapsed = perf_counter() - start
            phrase = docs[rows[number-1]["file"]][x:y]
            hint = f"[{number}] {phrase}" if margin > 0 else "no answer"
            item = dict(reader=args.reader, device=model.device.type, trial=trial, key=key, question=question, rows=rows,
                        margin=margin, number=number, hint=hint, seconds=elapsed, start=x, end=y)
            print(json.dumps(item), file=out, flush=True)
            if i % 20 == 0:
                print(args.reader, trial, i, elapsed, flush=True)


def accelerate(args, uuid, scratch, output):
    """In monitored job arguments. Collect isolated GPU proposals without Qwen loaded."""
    args.output = output
    collect(args)


def main():
    """In fresh output and pinned input folders. Execute one reader independently per process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=MODELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--directory", type=Path, default=Path("tests/tmp/readers"))
    parser.add_argument("--placement", type=Path, default=Path("tests/tmp/placement2"))
    parser.add_argument("--root", type=Path, default=Path("tests/tmp/scale-v1"))
    parser.add_argument("--scaled", action="store_true")
    parser.add_argument("--ranked-only", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="Isolated quality replay only")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if (args.scaled and args.ranked_only) or (args.validation_only and not args.scaled):
        parser.error("Choose --ranked-only for original trials or --validation-only for scaled")
    if args.gpu:
        if not args.scaled or args.output.suffix != ".jsonl":
            parser.error("GPU replay requires --scaled and a .jsonl output")
        with placement.bench.gpu_lock(), placement.gpu.device() as nvml:
            placement.run(args.output.stem, args.output.parent, nvml, worker_fn=accelerate, workload=args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
