"""Repack verified wider rankings without another model pass.

Index: attach_rankings, passage_support, margin_trials, evaluate, main.
"""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

from scripts import benchmark_retrieval as replay
from scripts.benchmark_context import widen
from scripts.retrieval_pools import finish_pool, paragraph_order, table_priority
from scripts.retrieval_scores import measure, union
from scripts.retrieval_variants import Span, pack, span


def attach_rankings(directory, config, snapshots):
    """In a completed context run. Attach only rankings by ID, rejecting incompatible or partial runs."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    expected = replay.encode(manifest)
    if hashlib.sha256(expected.encode()).hexdigest()[:20] != directory.name:
        raise ValueError("Wrong context run ID")
    if "ranker" not in manifest or any(manifest.get(k) != v for k, v in config.items()):
        raise ValueError("Incompatible context inputs")
    with closing(sqlite3.connect((directory / "results.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT config FROM identity").fetchall() != [(expected,)]:
            raise ValueError("Context identity mismatch")
        ranks = {qid: json.loads(raw) for qid, raw in db.execute(
            "SELECT qid, json_extract(trace, '$.ranks') FROM results")}
    if ranks.keys() != snapshots.keys():
        raise ValueError("Incomplete context run")
    for qid, snapshot in snapshots.items():
        snapshot["ranks"] = {key: [Span(*r) for r in ranks[qid][key]] for key in ("wide", "openings", "rare")}
    return hashlib.sha256(replay.encode(ranks).encode()).hexdigest()


def passage_support(passage, ranked):
    """In one expanded passage. Out summed reciprocal ranks of overlapping MiniLM windows."""
    return sum(1 / i for i, row in enumerate(ranked, 1)
               if row.file == passage.file and row.start < passage.end and passage.start < row.end)


def margin_trials(question, passages, sources, ranks):
    """In saved MiniLM order. Yield matched locked and free allocations and a compact input control."""
    order = paragraph_order(question, passages, sources)
    baseline = finish_pool(pack(order, sources, "merge"), passages, sources)
    tables = list(table_priority(question, passages, sources))
    ranked = ranks["wide"]
    extra = ranks["openings"] + ranks["rare"]
    bounds = union(widen(passages + ranked, sources, 384) + extra)
    yield "control", "baseline", baseline
    yield "input", "combined", bounds
    expanded = widen(passages, sources, 384)
    supported = sorted(expanded, key=lambda r: -passage_support(r, ranked))
    fallback = widen(ranked[:4], sources, 384)
    for budget in (7800, 10400, 13000, 15600, 18200, 20800):
        for name, items in (("original", expanded), ("supported", supported)):
            rows = pack(extra + items + fallback, sources, "merge", budget=budget)
            yield "budget", f"{name}-{budget}", rows
    for margin in (0, 64, 128, 192, 256, 384):
        context = widen(ranked, sources, margin)
        for budget in (2600, 3900, 5200, 7800):
            for name, seed in (("free", []), ("locked", baseline)):
                rows = pack(seed + tables + context + ranked + order, sources, "merge", budget=budget)
                yield "budget", f"{name}-{margin}-{budget}", finish_pool(rows, bounds, sources, budget)
        # Only the eight original passages and up to six additional excerpts.
        compact = union(widen(passages, sources, margin) + extra)
        yield "input", f"compact-{margin}", compact


def evaluate(snapshot, sources, facts, corpus, models):
    """In frozen inputs with saved ranks. Out separate per-margin traces with baseline comparisons."""
    started = perf_counter_ns()
    passages = list(map(span, snapshot["ranked"]))
    outputs = list(margin_trials(snapshot["question"], passages, sources, snapshot["ranks"]))
    elapsed = perf_counter_ns() - started
    trials = []
    for stage, name, rows in outputs:
        metrics = measure(rows, facts, sources)
        control = trials[0]["metrics"] if trials else metrics
        metrics.update(baseline_hits=control["hits"], baseline_text_hits=control["text_hits"])
        trials.append(dict(stage=stage, method=name, spans=rows, metrics=metrics))
    return dict(corpus=corpus, question=snapshot["question"], trials=trials, new_pairs=0, variants_ns=elapsed)


def main():
    """In a context run ID. Resume a distinct CPU study bound to rankings, scripts and source data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if len(args.run_id) != 20 or any(c not in "0123456789abcdef" for c in args.run_id):
        parser.error("Expected a context run ID")
    source = replay.study.run_path(replay.SOURCE)
    sets = replay.study.fixtures(False)
    plan, digest, snapshots = replay.load(source, sets)
    config = replay.identity(source, digest, snapshots, plan, None, None)
    for name in ("benchmark_context", "retrieval_pools"):
        config["scripts"][name] = hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
    config["rankings"] = attach_rankings(replay.OUTPUT / args.run_id, config, snapshots)
    config["parent"] = args.run_id
    config["scripts"]["benchmark_margins"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    directory = replay.OUTPUT / hashlib.sha256(replay.encode(config).encode()).hexdigest()[:20]
    replay.run(directory, config, sets, snapshots, None, None, evaluate)


if __name__ == "__main__":
    main()
