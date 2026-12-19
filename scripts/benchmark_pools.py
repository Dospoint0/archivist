"""Parallel retrieval follow-up. Run with .venv/bin/python -m scripts.benchmark_pools."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter_ns

from scripts import benchmark_retrieval as replay
from scripts.retrieval_jina import rerank
from scripts.retrieval_pools import (
    context_trials, finish_pool, paragraph_order, paragraph_trials, window_trials,
)
from scripts.retrieval_scores import measure
from scripts.retrieval_variants import pack, span


def evaluate(snapshot, sources, facts, corpus, models, *, workers):
    """In one question and resident workers. Out paired results, sharing one GPU across CPU branches.

    Only the parent sees the answer key, GPU and checkpoint. Propagate any branch failure
    before the caller commits this question.
    """
    started = perf_counter_ns()
    question = snapshot["question"]
    passages = list(map(span, snapshot["ranked"]))
    windows = list(map(span, snapshot["windows"] + snapshot["unscored"]))
    texts = {p.file: sources[p.file] for p in passages}
    order = paragraph_order(question, passages, texts)
    tasks = [workers.submit(fn, question, passages, texts, items) for fn, items in
             ((paragraph_trials, order), (context_trials, order), (window_trials, windows))]
    outputs = [("input", "retrieved", passages),
               ("control", "original-jina", list(map(span, snapshot["pool"])))]
    scores, computed, rerank_ns = None, 0, 0
    if models:
        before = perf_counter_ns()
        scores, computed = rerank(snapshot, texts, *models, candidates=order)
        rerank_ns = perf_counter_ns() - before
        neural = sorted(order, key=lambda r: -scores[r])
        selected = finish_pool(pack(neural, texts, "merge"), passages, texts)
        outputs.append(("pool", "paragraph-jina", selected))
    for task in tasks:
        outputs.extend(task.result())
    elapsed = perf_counter_ns() - started
    trials = [dict(stage=stage, method=name, spans=rows, metrics=measure(rows, facts, sources))
              for stage, name, rows in outputs]
    control = next(t["metrics"] for t in trials if t["method"] == "baseline")
    for trial in trials:
        trial["metrics"].update(baseline_hits=control["hits"], baseline_text_hits=control["text_hits"])
    return dict(corpus=corpus, question=question, trials=trials, new_pairs=computed,
                variants_ns=elapsed, rerank_ns=rerank_ns,
                memory=models[1].finish().model_dump(mode="json") if models else None,
                scores=[(r, scores[r]) for r in order] if models else None)


def main():
    """In CLI options. Run independent CPU families concurrently without forking a CUDA context."""
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as workers:
        replay.main(partial(evaluate, workers=workers), ("benchmark_pools", "retrieval_pools"))


if __name__ == "__main__":
    main()
