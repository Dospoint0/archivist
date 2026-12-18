# Retrieval-only replay

Run from the repository root on the original machine with an idle GPU.

```sh
.venv/bin/python -m scripts.benchmark_retrieval
```

Repeat the same command to resume. Each question commits all its alternatives together. A hard stop loses at most the current question. The path printed at startup is derived from the source snapshots, scripts, runtime and model. A change creates a separate run. Use one process at a time. Running again after completion refreshes the report. Use `--dry-run` for prerequisite checks or `--cpu-only` for a separate study excluding fresh Jina scores.

## Scope

This exploratory comparison follows prior inspection of both evaluation sets. It cannot serve as a blind release test. It needs the local, ignored schema-2 evidence run `b90e09ad618b4106a7aa1b462429732f` or a compatible complete set of input snapshots supplied with `--source RUN_ID`. It reads only the frozen retrieval inputs from that database. It makes no changes to production search.

The upstream retrieved passages are fixed. All methods operate on original source coordinates. Exact duplicate spans count once. Jina is the only model loaded. Previously scored windows are reused, and each new question/text pair is scored once. Both neural variants share that cache. No answer generation, binary selector, explanation, verifier, repeated deterministic passes or model downloads are involved. GPU checks sample after loading and between batches and may miss brief peaks. This is not a deployment memory or latency benchmark.

## Reviewing a run

Use the printed directory under `tests/tmp/retrieval/`. Check `status.json` for 120 completed questions before interpreting `summary.csv`. Compare each corpus separately, first using group `all`, then `2-fact`. Keep the following stages separate.

- `input` measures the retrieved passages and all eligible sentence windows.
- `shortlist` measures original admission against prefixes of one BM25 ranking. The eligible input already measures the uncapped set.
- `pool` compares the original Jina packing and a merged control with the experimental methods at 16 items and 2,600 UTF-8 bytes. BM25 ranks all eligible windows before the top 64 are packed. Compare retaining, skipping and merging overlaps. Other methods use merging and vary segmentation, paragraph expansion, heading/table grouping, clause splitting, query-term coverage, rank-based diversity or Jina reranking. Jina ranks the lexical top 64 or all eligible windows. The 300 and 1,200 byte window caps flank the original 600. The single and three-sentence variants use the final packing budget without an intermediate byte cap.
- `budget` reuses the BM25 top 64 with merging. Compare count and byte ceilings against `bm25-merge`. The joint 32-item, 10,400-byte case measures headroom.

## Scoring

`answer-key.json` maps question IDs to required facts, each with alternative [file, start, end] references. Offsets are Unicode characters, end exclusive. The union of returned spans must cover one full reference per fact. For two required facts the possible scores are 0, 0.5 and 1. Alternate citations and duplicate returns never earn extra credit.

- `macro` averages question scores. `weighted` divides total hits by required facts, giving a two-fact question twice the weight. `complete` counts questions with every fact recovered.
- `all_half` and `all_overlap` count questions where each fact has at least half or any of a listed quotation covered. These diagnose context loss. A partial match may miss the answer and a full match can contain irrelevant material. Equivalent unlisted references require manual review.
- `negative_nonempty` counts unanswerable queries with candidates. Retrieval provides context even for negatives. They are excluded from recall and never scored as false answers. `hits_per_kib` includes all returned bytes in the group, including duplicates.
- `results.sqlite3` contains `SELECT qid, trace FROM results`. Each JSON trace includes question, corpus, trial spans, per-fact coverage, cached and new Jina scores for GPU runs, and aggregate timings. Reconstruct excerpts by slicing the pinned vault text. Inspect disagreements, particularly tables, negation and multiple premises. `manifest.json` records provenance and `jina.log` retains native diagnostics.

For follow-up review, report paired gains and losses against the original per corpus, weighted and complete coverage, duplication and context cost. Separate changes in segmentation from reranking and larger budgets. Check the original text before interpreting differences as semantic improvements.

## Round two — parallel evidence pools

From the repository root, with the GPU idle, run

```sh
.venv/bin/python -m scripts.benchmark_pools
```

Repeat to resume. The same input, GPU, checkpoint, output and dry-run rules apply. One process owns SQLite and Jina. Three spawned workers evaluate CPU variants while the parent reranks paragraphs. Only the parent scores against references. Each checkpoint contains every method for one question. CPU-only runs omit `paragraph-jina`. The elapsed variant time includes concurrent GPU work, so do not add the two timings. This is an offline comparison, with no answer generation or changes to upstream retrieval.

The `retrieved` input, frozen `original-jina` pool and exact round-one `paragraphs` method are controls. The new `baseline` ranks all passage-local paragraphs using BM25, takes the top 64 and merges overlapping spans within 16 items and 2,600 UTF-8 bytes. After packing, it rejoins selected neighbors across whitespace within a retrieved passage only when the gap fits. This preserves every selected character. The same final step applies to all new variants.

| Method | Difference from baseline |
| --- | --- |
| reserved | Split compound questions on conjunctions or semicolons. Reserve equal item and byte shares per clause, then reuse spare capacity in global rank order. Simple questions retain the baseline. |
| table | Prioritize retrieved semicolon rows whose leading number appears in the query, alongside their nearest detected heading. Missing rows remain missing. |
| table-reserved | Prioritize table evidence before clause reservations and global backfill. |
| eight | Reduce the item ceiling to eight. |
| sentences-3 | Rank sliding three-sentence excerpts directly. |
| interleaved | Alternate paragraph and three-sentence rankings, paragraphs first. |
| expanded | Rank original sentence windows and expand lexical matches to their containing paragraph where possible. |
| paragraph-jina | Rerank the same top 64 paragraphs with Jina, reusing identical question/text scores. |
| extend-3900, extend-5200 | Retain the packed baseline first, then add more ranked context up to the indicated byte ceiling. |

Review `summary.csv` at 120/120. Compare each corpus and the two-fact subset independently. Prefer complete coverage, then weighted fact recall, inspecting losses and bytes used. The `text_` scores allow only uncovered whitespace, without dropping negation, punctuation or numbers. Paired columns prefixed `hits_` and `text_hits_` count questions against `baseline` under each scoring rule. Wins and losses count changes in fact count. Completed and lost_complete count transitions to and from full coverage. Inspect the actual spans in SQLite for substitutions that tie on counts. Larger budgets are a separate tradeoff. Treat the results as exploratory and review regressions before adopting a variant.
