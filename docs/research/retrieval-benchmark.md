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

## Round four — expanded sources and answer generation

The unit is one question or pair within **one known source**. Document selection across a library remains untested. Download the [SQuAD 2.0 development file](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) as `tests/tmp/expanded/dev.json`. Use Project Gutenberg's UTF-8 cache editions [1342](https://www.gutenberg.org/cache/epub/1342/pg1342.txt), [1661](https://www.gutenberg.org/cache/epub/1661/pg1661.txt), [2701](https://www.gutenberg.org/cache/epub/2701/pg2701.txt) and [84](https://www.gutenberg.org/cache/epub/84/pg84.txt) in the same directory as `1342.txt`, `1661.txt`, `2701.txt` and `84.txt`. The script checks the reconstructed sample digest. Changed editions can invalidate offsets.

Using the round-three MiniLM files and local Qwen3.5 2B Q4_K_M with the project's CUDA-enabled llama.cpp environment, run from the repository root with an idle GPU.

```sh
.venv/bin/python -m scripts.benchmark_expanded
.venv/bin/python -m scripts.benchmark_expanded_answers
.venv/bin/python -m scripts.score_expanded
```

The first two commands checkpoint each case in separate SQLite files in `tests/tmp/expanded/`. Restart with the same command. Keep a separate directory copy for changed inference settings or runtimes. The answer checkpoint checks the prompt hash and the loader verifies the model file. The scorer reads stored answers and writes `review.jsonl` with reference phrases, coordinates, answers, timing, telemetry and scores. Book coordinates use Python character offsets after newline normalization.

### Sample and retrieval

Seed 418 selects six single questions, one pair of questions and one impossible question per article across 35 articles. Four manually anchored questions per book add 16 cases. Every fifth article plus Moby-Dick and Frankenstein formed the initial validation split. Question pairs use a newline so missing or quoted punctuation cannot hide the second part. Two development queries were rerun after this correction. Labels and offsets were frozen before retrieval. Coverage requires at least one complete annotated answer span per fact at the correct location. This is a shorter target than round three's supporting quotations. A recovered answer string may lack enough context for reasoning.

BM25 ranks all paragraphs in an article or 750-character book windows every 500 characters. MiniLM ranks the top 32. For pairs, add up to 24 lexical candidates per part, rerank the union independently for each part, then alternate results and skip duplicates. Expand by the specified margin in characters on both sides, then try unexpanded excerpts. Merge overlaps, cap at 16 excerpts and count UTF-8 bytes before numbering. Only the final method is in the replay command.

| Allocation | Development /204 | Validation /57 | Facts /296 |
| --- | ---: | ---: | ---: |
| BM25, 3,900 bytes | 192 | 51 | 277 |
| Joint MiniLM, 3,900 | 197 | 55 | 287 |
| Separate MiniLM, 3,900 | 200 | 55 | 290 |
| Two-sentence and passage rankings combined, 3,900 | 202 | 55 | 292 |
| Separate, 128-character margin, 7,800 | 204 | 55 | 294 |
| Separate, 32-character margin, 11,700 | 204 | 57 | 296 |

The initial 7,800-byte selection missed the plague comparison and Ahab's reward. A follow-up sweep of margins and budgets used those validation results. The final row is therefore tuned on the expanded set. Larger tested budgets gave no further coverage gain. No claim of independent generalization follows from that result.

### Answer test

The model saw numbered excerpts and the question only. Generation used greedy decoding with a 6,144-token context and an 80-token response allowance. Each case ran once. The requested format was one short copied answer with an excerpt number per question or UNKNOWN for insufficient evidence. The scorer removes citations and normalizes English articles, ASCII punctuation, whitespace and case. Extra answers score zero. For pairs, missing lines get zero for that part and exact match requires both. F1 averages best token overlap per part. Citation location requires one valid citation per answer covering an annotated offset. It does not establish entailment. SQuAD negatives were labeled for their original paragraph. Other paragraphs in the expanded article may supply an answer, so abstention is agreement with the original label.

For the paired comparison, run both `scripts.benchmark_expanded_answers` and `scripts.score_expanded` again with `--compact`. This uses the same rankings and prompt instructions with a 3,900-byte cap and no margin. It permits missing facts and writes `compact.sqlite3` and `compact.jsonl`. Both the margin and byte limit differ between arms. The comparison measures the whole evidence allocation. The relaxed inclusion diagnostic searches the entire normalized response for at least one contiguous reference phrase per fact, ignoring order, extra text and citations. A contradiction can still contain the target phrase.

| Measure | 11,700 bytes | 3,900 bytes |
| --- | ---: | ---: |
| Complete evidence /261 | 261 | 255 |
| Exact answers /261 | 64 | 83 |
| Answerable token F1 | 0.500 | 0.596 |
| All target phrases present /261 | 188 | 203 |
| Correct citation locations /261 | 141 | 221 |
| Exact with correct locations /261 | 42 | 77 |
| Both parts exact /35 | 4 | 6 |
| Book cases exact /16 | 4 | 5 |
| Abstentions on negatives /35 | 6 | 4 |
| Responses reaching token limit /296 | 19 | 7 |
| Mean prompt tokens | 2,579 | 893 |
| Summed generation job seconds | 245.8 | 165.1 |
| Observed peak bytes | 2,092,826,624 | 2,076,049,408 |

With compact evidence, 28 answerable cases gained exact match and nine lost it. Only one loss coincided with missing reference evidence. On the 255 cases fully covered in both arms, F1 increased from 0.502 to 0.607. Compact evidence improved answer and citation scores despite six retrieval misses. Abstention and two-part questions remain weak. Timings include prompt tokenization and completion, exclude model loading and retrieval, and overlap CPU replay. These are single-run diagnostics. Neither arm establishes production behavior.

## Round five — answer size and source boundaries

### Matched Qwen replay

Use the completed round-four databases in place. Download [Unsloth's Qwen3.5 4B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf) to models/gguf/ with its original name. The runner checks SHA-256. The two GGUFs share the same token and merge tables. The 4B template also uses the empty thinking block for direct answers.

The preflight estimate allowed 2.741 GB for the file, 0.201 GB for FP16 keys and values (eight attention layers, four KV heads of width 256, 6,144 positions), about 0.055 GB for recurrent state and 0.9 GB for compute buffers and runtime overhead, informed by the 2B peak. These are decimal estimates. The NVML guard observes allocations after they happen. Run each pilot on an idle GPU and check measured headroom before proceeding.

```sh
.venv/bin/python -m scripts.benchmark_expanded_answers --4b --compact --pilot
.venv/bin/python -m scripts.benchmark_expanded_answers --4b --compact
.venv/bin/python -m scripts.score_expanded --4b --compact
```

Omit --compact throughout for the wide arm. Each pilot uses the longest recorded prompt and an in-memory database. Full runs read the original spans in case order, verify reconstructed prompt hashes and checkpoint separately by arm, weight hash, load settings and decoding settings. Scoring compares spans and prompt lengths with the original read-only run. Keep the original runtime fixed for resumes.

### Matched results

All 296 prompts per arm matched the original hashes and token counts. The longest compact and wide pilots peaked at 3,701,342,208 and 3,734,896,640 bytes. No context or batch reduction was needed.

| Metric | Compact 2B | Compact 4B | Wide 2B | Wide 4B |
| --- | ---: | ---: | ---: | ---: |
| Exact /261 | 83 | 194 | 64 | 179 |
| Answerable token F1 | 0.596 | 0.862 | 0.500 | 0.836 |
| Correct citation locations /261 | 221 | 236 | 141 | 174 |
| Exact and cited /261 | 77 | 181 | 42 | 121 |
| Both parts exact /35 | 6 | 23 | 4 | 20 |
| Book cases exact /16 | 5 | 13 | 4 | 14 |
| Negatives declined with standalone UNKNOWN /35 | 4 | 0 | 6 | 0 |
| Token limit reached /296 | 7 | 0 | 19 | 0 |
| Median seconds per case | 0.489 | 0.550 | 0.778 | 1.612 |
| Summed seconds | 165.1 | 167.6 | 245.8 | 486.2 |
| Observed peak bytes | 2,076,049,408 | 3,707,633,664 | 2,092,826,624 | 3,741,188,096 |

Paired 4B gains/losses against 2B were 109/5 compact and 89/10 wide on exact with citation, 113/2 and 119/4 on exact, 17/0 and 16/0 on both parts exact, and 0/4 and 0/6 on negative abstentions. Compact 4B had the strongest joint score. Wide 4B had better book results (11 versus eight exact with correct locations). Treat timings as single runs with overlapping CPU work. Compact 4B averaged 8.9 completion tokens versus 16.8 for 2B. Similar total time does not establish equal decoding speed. The observed worst peak left 258,811,904 bytes under the cap with only the answer model on the GPU.

### CPU reader control

[Deepset MiniLM](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) was trained on SQuAD 2.0. Save model.safetensors, config.json, tokenizer_config.json, special_tokens_map.json and vocab.txt from that revision under tests/tmp/expanded/reader/. Run `.venv/bin/python -m scripts.benchmark_reader` with PyTorch 2.15.0 and Transformers 5.27.0. Inspect reader.jsonl alongside compact.sqlite3. Each prediction stores the logit margin, one-based excerpt number and half-open source character offsets.

This control changes the answering method. Split the provided question lines and score each against every compact excerpt independently. Use 384-token windows with 96-token overlap. Choose the highest start-plus-end score relative to that window's null score, limiting spans to 30 tokens. Abstain at a margin of zero or lower. Copy the selected substring and attach the excerpt number in code. This tests short extractive answers only. The original scorer checks citation location at excerpt granularity. It does not verify an explanation or establish that an excerpt entails an answer.

### Why test a reader?

On the compact 2B run, 109 answerable responses contained all target phrases and cited the right excerpts but missed exact match. Inclusion can also occur in an incorrect response. Among 226 single questions, 210 had an annotated answer in the first compact excerpt. These observations motivate testing boundaries and distractors separately. [Liu et al.](https://aclanthology.org/2024.tacl-1.9/) found sensitivity to context position in other QA settings. Here, rank and relevance are confounded.

The reader reproduced all annotated start and end coordinates for 156/261 cases, including 10/16 book cases. Nine additional cases passed normalized exact match and excerpt citation checks. Relative to compact 2B, the reader gained 105 and lost 17 on exact plus citation, gained 18 and lost two on pairs, and gained 16 and lost two on negative abstention.

The following exploratory sensitivity check reuses saved predictions. Pass the margin threshold to benchmark_reader.evaluate and require every part to exceed it. A partial abstention counts as declining a case in the last column.

| Threshold | Exact and cited /261 | Negatives declined /35 | Answerable cases declined /261 |
| ---: | ---: | ---: | ---: |
| −4 | 169 | 11 | 3 |
| 0 | 165 | 18 | 11 |
| 4 | 157 | 23 | 35 |
| 8 | 138 | 30 | 77 |

[SQuAD 2.0](https://arxiv.org/abs/1806.03822) labels answerability for a paragraph. Our retrieval searches an article, so a negative label may miss an answer elsewhere. The reader has a training-domain advantage on 245 of 261 answerable cases. The 16 book questions are a small transfer check with no book negatives. [Kamath et al.](https://aclanthology.org/2020.acl-main.503/) describe confidence failures across domains. Before choosing a threshold, test new book and note questions with negatives checked against the full searchable source, and score inference and synthesis separately.

### Limiting the CPU reader's search

Run the reader again with `--leading` to write reader-leading.jsonl. Use only the first compact excerpt for single questions and the first two for pairs, with both excerpts available to each part. This exploratory variant followed inspection of rank and the first reader run.

| Metric | All compact excerpts | Leading excerpts |
| --- | ---: | ---: |
| Complete evidence /261 | 255 | 242 |
| Exact /261 | 171 | 178 |
| Exact and cited /261 | 165 | 175 |
| All literal coordinates correct /261 | 156 | 165 |
| Answerable F1 | 0.764 | 0.786 |
| Both parts exact /35 | 22 | 22 |
| Book cases exact /16 | 11 | 11 |
| Negatives declined /35 | 18 | 28 |
| Answerable cases with any part declined /261 | 11 | 26 |
| Sum of reader seconds /296 cases | 81.5 | 18.9 |

Narrowing the search improved precision on this sample while removing reference evidence in 13 more cases. On the leading excerpts, lowering the threshold to −4 raised exact with citation to 181 but reduced negative abstentions to 21. The full compact reader produced identical predictions on a second pass (84.1 seconds). Both CPU variants used four threads with CUDA hidden. Timings omit model loading and retrieval and overlap other work. The loader reported two unused BERT pooler tensors and no missing QA weights.

### What a citation check catches

For compact 4B, parse the output with score_expanded.responses. Require one line per question, one valid citation per line and a nonempty case-sensitive substring of that cited excerpt for each stripped phrase. This accepts 226/261 answerable responses, including 173 of 181 exact and correctly located ones. It also accepts **28/35 negatives**. Six negative responses contain UNKNOWN alongside other text and fail the original standalone rule. Keep literal copying, evidence relevance and answerability as separate checks.

Two post hoc simulations use the saved compact 4B and leading reader answers. They require no extra GPU inference.

| Rule | Exact and cited /261 | Negatives declined /35 | Answerable cases declined /261 |
| --- | ---: | ---: | ---: |
| Keep 4B only when every reader margin exceeds zero | 168 | 28 | 26 |
| Require positive margins and identical ordered normalized phrases, return the reader spans | 133 | 34 | 119 |

For both rules, return UNKNOWN for the whole question on failure. For agreement, apply score_expanded.tokens to each phrase from responses and compare lists. Strict agreement declines nearly half the answerable cases. The simpler margin check loses seven exact and cited answers relative to the leading reader alone at the same negative abstention count. These simulations use the existing labeled sample and do not establish a deployment rule.

For a follow-up outside SQuAD, [QASPER](https://allenai.org/data/qasper) provides full papers, unanswerable flags and supporting evidence. Evaluate source selection against its evidence labels and score short answers separately from free-form responses. This would test the transfer of both the reader and the abstention rule. No QASPER cases were used here.
