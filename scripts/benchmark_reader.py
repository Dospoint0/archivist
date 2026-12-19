"""CPU-only extractive control on the expanded study's frozen compact evidence.

Index: best_span, extract, evaluate, main.
"""
import argparse
import hashlib
import json
import time
from statistics import mean

from scripts.benchmark_expanded_answers import frozen
from scripts.expanded_questions import ROOT, dataset
from scripts.retrieval_variants import excerpt
from scripts.score_expanded import score

FILES = {
    "model.safetensors": "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6",
    "config.json": "688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "c95bd2738add69376f7b8dea64d917128f949f174daa48910c5d8bf87bad36e2",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def best_span(start, end, offsets, segments):
    """In one window's logits and offsets. Out best context span versus CLS, at most 30 tokens."""
    valid = [i for i, segment in enumerate(segments) if segment == 1 and offsets[i][1] > offsets[i][0]]
    return max((start[i] + end[j] - start[0] - end[0], offsets[i][0], offsets[j][1])
               for pos, i in enumerate(valid) for j in valid[pos:pos + 30])


def extract(question, rows, docs, tokenizer, model):
    """In one question and numbered excerpts. Out winning margin and original character coordinates."""
    contexts = [excerpt(docs, row) for row in rows]
    batch = tokenizer([question] * len(rows), contexts, max_length=384, stride=96,
                      truncation="only_second", padding=True, return_offsets_mapping=True,
                      return_overflowing_tokens=True, return_tensors="pt")
    offsets = batch.pop("offset_mapping").tolist()
    indices = batch.pop("overflow_to_sample_mapping").tolist()
    output = model(**batch)
    candidates = []
    for k, idx in enumerate(indices):
        margin, x, y = best_span(output.start_logits[k].tolist(), output.end_logits[k].tolist(),
                                 offsets[k], batch.sequence_ids(k))
        row = rows[idx]
        candidates.append((margin, idx + 1, row.start + x, row.start + y))
    return max(candidates)


def evaluate(case, rows, docs, spans, threshold=0):
    """In scored spans and labels. Out source copies, original metrics and stricter coordinate matches."""
    lines = [f"{docs[rows[n-1].file][x:y]} [{n}]" if margin > threshold else "UNKNOWN"
             for margin, n, x, y in spans]
    text = "\n".join(lines)
    anchored = bool(case["f"]) and all(
        margin > threshold and rows[n-1].file == case["file"] and [x, y] in fact
        for (margin, n, x, y), fact in zip(spans, case["f"], strict=True))
    return dict(text=text, anchored=anchored, **score(case, rows, docs, text))


def main():
    """In local pinned CPU weights and saved spans. Write predictions and print fixed zero-margin results."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leading", action="store_true", help="Limit excerpt count to question line count")
    leading = parser.parse_args().leading
    export = ROOT / ("reader-leading.jsonl" if leading else "reader.jsonl")
    folder = ROOT / "reader"
    for name, digest in FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed reader file {name}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(folder, local_files_only=True).cpu().eval()
    docs, cases = dataset()
    selections, _ = frozen(True, docs, cases)
    results = []
    with torch.inference_mode(), export.open("w", encoding="utf-8") as out:
        for i, rows in selections.items():
            case = cases[i]
            before = time.perf_counter()
            parts = case["q"].splitlines()
            evidence = rows[:len(parts)] if leading else rows
            spans = [extract(q, evidence, docs, tokenizer, model) for q in parts]
            elapsed = time.perf_counter() - before
            item = dict(id=i, predictions=spans, seconds=elapsed, facts=len(case["f"]),
                        book=case["file"].isdigit(), **evaluate(case, evidence, docs, spans))
            print(json.dumps(item), file=out, flush=True)
            results.append(item)
    for name, group in {
        "answerable": [r for r in results if r["facts"]],
        "pairs": [r for r in results if r["facts"] == 2],
        "books": [r for r in results if r["book"]],
        "negative": [r for r in results if not r["facts"]],
    }.items():
        print(name, len(group), "exact", sum(r["exact"] for r in group),
              "both", sum(r["exact"] and r.get("cited", False) for r in group),
              "anchored", sum(r["anchored"] for r in group),
              "F1", mean(r["f1"] for r in group), "unknown", sum(r["unknown"] for r in group))
    print("seconds", sum(r["seconds"] for r in results))


if __name__ == "__main__":
    main()
