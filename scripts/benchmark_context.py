"""CPU-only wider retrieval study. Run with .venv/bin/python -m scripts.benchmark_context.

Index: model_files, MiniLM, widen, rare_matches, rankings, context_trials, evaluate, main.
"""
import hashlib
import re
from functools import partial
from pathlib import Path
from time import perf_counter_ns

from scripts import benchmark_retrieval as replay
from scripts.retrieval_pools import finish_pool, paragraph_order, table_priority
from scripts.retrieval_scores import measure, union
from scripts.retrieval_variants import Span, bm25, clauses, excerpt, pack, segments, span

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
}


def model_files(root):
    """In local model directory. Out verified paths, failing before loading unpinned artifacts."""
    for name, digest in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model file {name}")
    return root / "tokenizer.json", root / "model_quint8_avx2.onnx"


class MiniLM:
    def __init__(self, root):
        """In local weights. Load one CPU session and bind optional package versions to checkpoints."""
        import numpy
        import onnxruntime as ort
        import tokenizers

        tokenizer, model = model_files(root)
        self.identity = dict(model=MODEL, revision=REVISION, files=FILES, numpy=numpy.__version__,
                             onnxruntime=ort.__version__, tokenizers=tokenizers.__version__)
        self.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=512, strategy="only_second")
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 5
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def rank(self, question, items, sources):
        """In candidate spans. Out stable descending logit order and count of truncated model inputs."""
        import numpy as np

        scores = {}
        truncated = 0
        for i in range(0, len(items), 8):
            batch = items[i:i + 8]
            data = self.tokenizer.encode_batch([(question, excerpt(sources, r)) for r in batch])
            truncated += sum(bool(d.overflowing) for d in data)
            inputs = {name: np.array([getattr(d, attr) for d in data], dtype=np.int64)
                      for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                         ("token_type_ids", "type_ids"))}
            logits = self.session.run(None, inputs)[0].flatten()
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite MiniLM score")
            scores.update(zip(batch, logits.tolist(), strict=True))
        return sorted(scores, key=lambda r: -scores[r]), truncated


def widen(rows, sources, margin):
    """In original offsets. Out symmetric character extensions clipped to the same source file."""
    return [Span(r.file, max(0, r.start - margin), min(len(sources[r.file]), r.end + margin)) for r in rows]


def rare_matches(question, sources):
    """In query and chapters. Out context around the least frequent repeated query word."""
    words = set(re.findall(r"\w+", question.casefold()))
    positions = {w: [] for w in words}
    for file, text in sorted(sources.items()):
        for match in re.finditer(r"\w+", text):
            word = match[0].casefold()
            if word in words and len(positions[word]) < 5:
                positions[word].append(Span(file, *match.span()))
    candidates = [(len(rows), word) for word, rows in positions.items() if 2 <= len(rows) <= 4]
    return widen(positions[min(candidates)[1]], sources, 400) if candidates else []


def rankings(question, passages, sources, ranker):
    """In unlabeled chapters. Out local, wider and chapter-opening rankings for independent ablations."""
    chapters = [Span(k, 0, len(v)) for k, v in sorted(sources.items()) if v]
    openings = [Span(r.file, 0, min(1050, r.end)) for r in chapters]
    local = bm25(question, segments(passages, sources, 5), sources)[0][:24]
    windows = list(segments(chapters, sources, 5))
    global_order = bm25(question, windows, sources)[0][:24]
    split = (clauses(question, windows, sources) or [])[:16]
    candidates = list(dict.fromkeys(local + global_order + split))
    wide, a = ranker.rank(question, candidates, sources)
    frozen, b = ranker.rank(question, local, sources)
    heads, c = ranker.rank(question, openings, sources)
    lexical = bm25(question, openings, sources)[0]
    seen = {r.file for r in passages if r.start <= 384}
    extra = []
    for ranking in (lexical, heads):
        unseen = [h for h in ranking if h.file not in seen]
        extra.extend(unseen[:1])
    return dict(local=frozen, wide=wide, openings=list(dict.fromkeys(extra)), lexical=global_order,
                rare=rare_matches(question, sources),
                pairs=len(candidates) + len(local) + len(openings), truncated=a + b + c)


def context_trials(question, passages, sources, ranks):
    """In label-free rankings. Yield frozen controls, distinct expanded inputs and bounded selections."""
    order = paragraph_order(question, passages, sources)
    baseline = finish_pool(pack(order, sources, "merge"), passages, sources)
    tables = list(table_priority(question, passages, sources))
    yield "control", "baseline", baseline
    yield "input", "retrieved", union(passages)
    for margin in (128, 256, 384):
        expanded = widen(passages, sources, margin)
        yield "input", f"margin-{margin}", union(expanded)
    windows = widen(ranks["wide"], sources, 384)
    heads = ranks["openings"]
    extra = heads + ranks["rare"]
    bounds = union(expanded + extra + windows)
    yield "input", "expanded-windows", union(expanded + windows)
    yield "input", "expanded-openings", union(expanded + heads)
    yield "input", "expanded-rare", union(expanded + extra)
    yield "input", "combined", bounds
    for budget in (2600, 3900, 5200, 7800, 10400, 15600, 20800, 26000):
        for name, items in (
            ("frozen-mini", ranks["local"]),
            ("wide-bm25", widen(ranks["lexical"], sources, 384)),
            ("wide-mini", ranks["wide"]),
            ("wide-small", widen(ranks["wide"], sources, 128)),
            ("wide-context", windows),
            ("combined", windows[:4] + extra + expanded + windows),
            ("passage-first", expanded + extra + windows),
            ("locked-mini", baseline + tables + ranks["local"]),
            ("locked-wide", baseline + tables + ranks["wide"]),
        ):
            frozen = name in ("frozen-mini", "locked-mini")
            prefix = [] if name.startswith("locked-") else tables
            selected = pack(prefix + items + order, sources, "merge", budget=budget)
            pool = finish_pool(selected, passages if frozen else bounds, sources, budget)
            yield "budget", f"{name}-{budget}", pool


def evaluate(snapshot, sources, facts, corpus, models, *, ranker):
    """In a snapshot and offline key. Record rankings and costs, scoring only after selection."""
    started = perf_counter_ns()
    question = snapshot["question"]
    passages = list(map(span, snapshot["ranked"]))
    ranks = rankings(question, passages, sources, ranker)
    outputs = list(context_trials(question, passages, sources, ranks))
    elapsed = perf_counter_ns() - started
    trials = [dict(stage=stage, method=name, spans=rows, metrics=measure(rows, facts, sources))
              for stage, name, rows in outputs]
    control = trials[0]["metrics"]
    for trial in trials:
        trial["metrics"].update(baseline_hits=control["hits"], baseline_text_hits=control["text_hits"])
    return dict(corpus=corpus, question=question, trials=trials, ranks=ranks, new_pairs=0, variants_ns=elapsed)


def main():
    """In pinned local fixtures and model. Resume a CPU-only study isolated from frozen runs."""
    source = replay.study.run_path(replay.SOURCE)
    sets = replay.study.fixtures(False)
    plan, digest, snapshots = replay.load(source, sets)
    ranker = MiniLM(replay.OUTPUT.parent / "round3")
    config = replay.identity(source, digest, snapshots, plan, None, None)
    config["ranker"] = ranker.identity
    for name in ("benchmark_context", "retrieval_pools"):
        config["scripts"][name] = hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
    directory = replay.OUTPUT / hashlib.sha256(replay.encode(config).encode()).hexdigest()[:20]
    replay.run(directory, config, sets, snapshots, None, None, partial(evaluate, ranker=ranker))


if __name__ == "__main__":
    main()
