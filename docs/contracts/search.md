# Search

[Current CLI preset](../research/no-switch.md#runtime-contract) (2026-12-19). The default uses CPU Qwen3 embeddings and CPU Jina tiny reranking. Retrieval order supplies the stable one-based IDs for each ask.

SPEC D17, D19, D29, D34, D38, D40, D47, D48, D70, D76 and S-13, S-14. Module `archivist.search` (Python). See types.md and index.md. Search borrows the resident profile/index handles; no filesystem writes or backend/model acquisition in this module.

```python
class SearchIndex(Protocol):
    def hybrid(self, question: str, *, limit: int) -> tuple[IndexHit, ...]: ...
    def neighbors(self, files: Sequence[str]) -> tuple[str, ...]: ...
    def chunks_for(self, files: Sequence[str]) -> tuple[IndexHit, ...]: ...

class Ranker(Protocol):
    def score(self, question: str, texts: Sequence[str]) -> Sequence[float]: ...

class SearchResult(BaseModel):
    passages: tuple[Passage, ...]
    closest_note: str | None

def search(question: str, index: SearchIndex, reranker: Ranker, *, top_k: int = 8) -> SearchResult: ...
```

- P-95: Blank or whitespace-only question returns empty and does not call Index/Ranker. Limit positive integer excluding bool. Use hybrid top 20 (or top_k if larger); seed one-hop expansion with distinct files in the hybrid list (link-only companions have edges mapped to their user-note equivalents; entity/source links resolve to graph paths by Index/engine). Take at most 10 additional chunks, in stable chunk retrieval order, excluding any chunk ID already selected. Keep the first occurrence of duplicate IDs. Empty hybrid or no candidates returns empty with no reranker invocation.
- P-96: Score candidates in one call using raw chunk text; all scores must be finite numbers and one per candidate. Sort decreasing score, then original candidate order, then take top_k. `Passage` has indexed file/location, verbatim raw chunk and reranker score. No threshold; Answer decides not found. Closest note is best ranked returned candidate whose document is user `note` (its path) or whose `companion` has `source_file`. No fallback to entity/summary pages. Real Ranker adapter wraps GGUF cross-encoder llama.cpp scoring, accountable to the selected group profile's exact input limit and runtime compatibility; no inference in contract tests. No heuristically fabricated scores when runtime fails.
- Unit tests use deterministic index and ranker fakes, and measure dedup/order, graph cap, source path and failures. GPU tests measure group fit via catalog contract rather than timing a fake.

## Review round 1 (P-132 to P-135)
- **P-132.** The reranker is a standalone `Ranker` adapter (`LlamaRanker`) around the resident llama.cpp handle, called by Search; it is not registered as a txtai pipeline component (S-13's "plugged into txtai" wording). Same model, runtime and placement.
- **P-133.** A question that alone exceeds the reranker input limit raises `RankerError` ("question too long"). A chunk that doesn't fit together with the question is scored in consecutive token windows that each fit (no overlap, no dropped text); its score is the maximum window score.
- **P-134.** `LlamaRanker` requires the context's pooling type to be rank; any other handle is rejected at construction with `RankerError`.
- **P-135.** Tokenizer failures are wrapped in `RankerError` with the cause chained.

## Reranker formats

For models without a rerank template, use the vocabulary's BOS, EOS and separator flags. For the pinned Qwen3 Reranker 0.6B Q8, require the exact built-in rerank prompt and classifier labels in `yes`, `no` order. The first output scores relevance. Reject unknown or conflicting templates. Only the fixed prompt fragments can introduce special tokens. The question and each document are tokenized as plain text. Count all prompt fragments against every window's input limit (P-133).
