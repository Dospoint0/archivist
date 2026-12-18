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

## Round three — frozen supplements and wider search

Run the frozen study with `.venv/bin/python -m scripts.benchmark_pools --cpu-only`. The four new 3,900-byte variants lock the exact baseline first, then try matching table rows. They spend the remaining space on global paragraphs (`table`), interleaved query clauses (`clauses`), ranked five-sentence windows (`windows`) or the original passages in retrieval order (`passages`). All finish with global paragraph backfill and the same whitespace repair. Clauses are an approximation to premises and have no access to labels. Unspent baseline space carries over.

The **separate wider study** reads the full pinned corpus for each question, including chapters outside the frozen input. It uses an optional CPU-only [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) with the AVX2 quantized export. The measured environment had numpy 2.5.5, tokenizers 0.23.3 and onnxruntime 1.32.0. These are research dependencies only. With those available, prepare the local files once. The runner checks both SHA-256 hashes before loading.

```sh
mkdir -p tests/tmp/round3
base=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a
curl -fL "$base/tokenizer.json" -o tests/tmp/round3/tokenizer.json
curl -fL "$base/onnx/model_quint8_avx2.onnx" -o tests/tmp/round3/model_quint8_avx2.onnx
.venv/bin/python -m scripts.benchmark_context
.venv/bin/python -m scripts.benchmark_margins CONTEXT_RUN_ID
```

Replace CONTEXT_RUN_ID with the directory name printed by benchmark_context. Repeat either Python command to resume. The second reads only the saved rankings from the completed parent, validates its identity against the current inputs and scripts and writes an independent study. Both use the original SQLite checkpoint and CSV conventions. The progress counter refers to Jina only. MiniLM pair counts and truncated pairs are in each context trace under `ranks`. Long pairs truncate the document for scoring only. All evidence retains original source coordinates.

- **Candidates.** Rank sliding five-sentence spans by BM25. Score the top 24 from the frozen passages separately. For wider search, deduplicate those 24 with the corpus top 24 and up to 16 interleaved corpus hits for compound questions. Sort by descending MiniLM logit. Each list uses batches of eight. Compare the lexical-only corpus top 24 separately.
- **Expanded inputs.** Extend each frozen passage at both ends by 128, 256 or 384 characters within its file. At 384, compare adding wider ranked windows with the same margin, chapter openings, and rare word context. Take the first 1,050 characters of the first unseen chapter under each of BM25 and MiniLM, deduplicated. A chapter is seen if a frozen passage starts within its first 384 characters. For the least frequent query word occurring two to four times, add 400 characters on each side of every match, breaking ties alphabetically. These heuristics follow inspection of misses. Input unions indicate available evidence before packing.
- **Budgets.** All bounded arms allow 16 excerpts and try frozen table matches before new candidates, then backfill from the frozen paragraph ranking. Locked arms put the baseline first. Frozen MiniLM stays inside the eight passages. Wider MiniLM uses raw windows, 128-character or 384-character margins. Combined prioritizes four expanded windows, then extra openings and rare matches, expanded passages and remaining windows. Passage-first starts with expanded passages before extras and windows.
- **Sensitivity.** Repack the wider MiniLM ranking with margins from zero to 384. Try unexpanded ranked windows before paragraph backfill. Compare retaining the baseline with allowing replacement. Compact input unions omit wider windows entirely. They have a variable byte cost and are separate from bounded trials.

Larger inputs may exceed the eventual inference context. These runs measure quotation coverage only. The fourteen negatives have no required facts. No method here demonstrates abstention, answer quality or memory use during generation.

### Passage ordering and measured coverage

The margin replay also tests passage order at larger budgets. Both arms start with unseen openings and rare matches. They try the eight original passages expanded by 384 characters, then the top four wider MiniLM windows with the same margin. The supported arm sorts expanded passages by the sum of reciprocal ranks of all overlapping MiniLM windows in the same file, retaining original order for ties. This comparison uses overlap merging without extra whitespace joins.

All three CPU studies completed 120 questions each. Complete counts below allow missing whitespace only. The last column requires exact coverage including whitespace. The two-fact column is a subset of complete. Byte ceilings are UTF-8, with at most 16 items.

| Variant | Mean bytes | D85 /72 | Babbage /34 | Two-fact /34 | Facts /140 | Complete /106 | Strict /106 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 2,577 | 38 | 23 | 9 | 85 | 61 | 56 |
| table-3900 | 3,739 | 43 | 26 | 14 | 96 | 69 | 62 |
| clauses-3900 | 3,716 | 41 | 26 | 13 | 96 | 67 | 59 |
| windows-3900 | 3,894 | 45 | 27 | 15 | 104 | 72 | 67 |
| passages-3900 | 3,872 | 49 | 26 | 15 | 102 | 75 | 70 |
| locked-mini-3900 | 3,888 | 52 | 27 | 17 | 112 | 79 | 73 |
| free-128-2600 | 2,591 | 58 | 29 | 20 | 119 | 87 | 87 |
| locked-192-3900 | 3,888 | 62 | 29 | 22 | 123 | 91 | 91 |
| free-192-3900 | 3,889 | 63 | 29 | 23 | 126 | 92 | 92 |
| supported-10400 | 9,715 | 67 | 33 | 30 | 134 | 100 | 100 |
| supported-13000 | 12,234 | 72 | 33 | 33 | 139 | 105 | 105 |
| original-15600 | 14,742 | 69 | 34 | 33 | 137 | 103 | 103 |
| supported-15600 | 14,616 | 72 | 34 | 34 | 140 | 106 | 106 |

The free 2,600-byte arm lost baseline completion on alice-18. The free 3,900-byte arm lost no baseline completions, though it can replace individual spans. The 13,000-byte supported arm missed babbage-32. Packing is greedy, so independently increasing a budget can change the selected spans and lose a fact. A perfect in-sample quotation score is a ceiling on this metric. Validate the heuristics on unseen books and questions before drawing conclusions about generalization.
