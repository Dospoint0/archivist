"""CPU reader control for original personal notes. Run with python -m scripts.benchmark_notes."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from scripts.benchmark_reader import FILES, ROOT, extract
from scripts.retrieval_scores import answer_key
from scripts.retrieval_variants import Span, bm25, excerpt
from scripts.score_expanded import tokens

NOTES = Path(__file__).resolve().parents[1] / "tests/fixtures/evaluation-notes"


def dataset():
    """In frozen notes and labels. Out documents, cases and exact offsets, rejecting ambiguous quotes."""
    docs = {p.name: p.read_text(encoding="utf8") for p in sorted((NOTES / "vault").glob("*.md"))}
    cases = [json.loads(line) for line in (NOTES / "questions.jsonl").read_text().splitlines()]
    return docs, cases, answer_key(cases, docs)


def predict(question, docs, tokenizer, model):
    """In question and vault only. Out top note and positive-margin span per line, or None for abstention."""
    items = [Span(name, 0, len(body)) for name, body in docs.items()]
    for part in question.splitlines():
        ranked, _ = bm25(part, items, docs)
        best = ranked[0]
        margin, _, start, end = extract(part, [best], docs, tokenizer, model)
        yield best.file, Span(best.file, start, end) if margin > 0 else None


def measure(results, facts, docs):
    """In predictions and ordered gold spans. Out whole-case metrics, separating missed notes from missed answers."""
    if not facts:
        return dict(declined=all(span is None for _, span in results))
    pairs = list(zip(results, facts, strict=True))
    return dict(
        retrieved=all(any(file == ref.file for ref in refs) for (file, _), refs in pairs),
        anchored=all(span in refs for (_, span), refs in pairs),
        cited=all(span is not None and any(
            span.file == ref.file and tokens(excerpt(docs, span)) == tokens(excerpt(docs, ref))
            for ref in refs) for (_, span), refs in pairs),
    )


def main():
    """In local pinned MiniLM. Write prediction coordinates under tests/tmp and print CPU totals, failing on drift."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    folder = ROOT / "reader"
    for name, digest in FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed reader file {name}")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(folder, local_files_only=True).cpu().eval()
    docs, cases, gold = dataset()
    totals = Counter()
    with torch.inference_mode(), (ROOT / "notes-reader.jsonl").open("w") as out:
        for case in cases:
            start = time.perf_counter()
            results = list(predict(case["question"], docs, tokenizer, model))
            elapsed = time.perf_counter() - start
            metrics = measure(results, gold[case["id"]], docs)
            totals.update(metrics)
            totals[case["kind"]] += 1
            totals["seconds"] += elapsed
            print(json.dumps(dict(id=case["id"], results=results, seconds=elapsed, **metrics)), file=out)
    print(dict(totals))


if __name__ == "__main__":
    main()
