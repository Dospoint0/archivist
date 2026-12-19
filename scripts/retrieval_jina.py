"""Run only the local Jina reranker, sharing scores across shortlist policies."""
import math
import os
from contextlib import closing, contextmanager

from archivist.search import LlamaRanker
from scripts import benchmark_gguf as bench
from scripts import evidence_gpu as gpu
from scripts.retrieval_variants import excerpt, span


@contextmanager
def native_log(path):
    """In run log path. Append native diagnostics while restoring stderr even on failure."""
    with path.open("ab") as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


@contextmanager
def resident(candidate, nvml):
    """In verified run profile and locked GPU. Yield ranker and sampler, releasing weights on exit."""
    files = bench.verify_model_files(bench.model_store(), candidate.model.artifacts)
    sampler = gpu.idle(nvml)
    profile = candidate.profile
    backend = bench.LlamaCppBackend(bench.RUNTIME_ID, {profile.id: candidate.settings})
    with closing(backend.load(profile, files, nvml.device.uuid)) as handle:
        sampler.observe("load", os.getpid())
        gpu.guard(sampler)
        yield LlamaRanker(handle.llama, input_limit=profile.roles[0].limit.max_input), sampler


def rerank(snapshot, sources, ranker, sampler, *, candidates=None):
    """In frozen scores and unseen spans. Out shared finite scores and new pair count. Abort on GPU problems."""
    scores = {span(row): row["score"] for row in snapshot["windows"]}
    cached = {excerpt(sources, r): score for r, score in scores.items()}
    if candidates is None:
        candidates = map(span, snapshot["unscored"])
    missing = {r: excerpt(sources, r) for r in candidates}
    texts = list(dict.fromkeys(text for text in missing.values() if text not in cached))
    for index in range(0, len(texts), 16):
        batch = texts[index:index + 16]
        values = ranker.score(snapshot["question"], batch)
        cached.update(zip(batch, values, strict=True))
        sampler.observe("run", os.getpid())
        gpu.guard(sampler)
    scores.update({r: cached[text] for r, text in missing.items()})
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Nonfinite Jina score")
    return scores, len(texts)
