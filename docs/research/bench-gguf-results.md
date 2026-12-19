# Preliminary GGUF runs — not release evidence

Hardware: RTX 4070 Laptop, NVIDIA driver 620.85.02, Python 3.12.16, official llama-cpp-python 0.3.19 cu124 with owner-approved CUDA 12 and cuBLAS dependencies. Corpus: the D85 chapter snapshot `1cc5271e83a1ab07f843a6a9b1698a37fc70fd0de4799f114e9dadff82fc9c0a`. Candidate hashes are in [benchmark-gguf-artifacts.json](benchmark-gguf-artifacts.json). Runs are repo-lock guarded. Model snapshots not in Git; commands and configuration are in `scripts/benchmark_gguf.py`.

| Candidate | Outcome | Observed peak (bytes) |
| --- | --- | ---: |
| Qwen3.5 0.8B Q8, JSON answer smoke | Generated `{ "text": "blue" }` on the live CUDA runtime after explicitly assigning input weights to CUDA. Smoke only. | not measured |
| Qwen3 Embedding Q8, 512 context/512 effective input | Loaded; full indexing warmup failed in `llama_decode` with `-1`. | 1,172,176,896 (partial) |
| Qwen3 Embedding Q8, 1024 context/480 effective input (original adapter) | Same failure. The pinned Python binding packs multiple sequence IDs into pooled embedding requests, while its context defaults to one sequence. | 1,232,994,304 (partial) |
| Qwen3 Embedding Q8, 1024 context/480 effective input (single-sequence adapter) | Completed real chapter indexing and a six-question smoke; gold-source recall@8 was 5/6 (Alice 3/3, Fairnilee 2/3) across the four answerable questions. Timed workload 8.43 seconds. This is a smoke subset, not a full benchmark. | 1,235,091,456 |
| Qwen3.5 0.8B Q8, extraction with output cap 512 | Completed one pass over 18 labelled chapters in 168.48 seconds (inference pass only). **0/192 gold entities**; D93 failed. | 1,551,761,408 |
| Qwen3.5 2B Q4_K_M, extraction with output cap 512 | Stopped on truncated structured JSON in Alice chapter I. | 2,027,814,912 (partial) |
| Qwen3.5 0.8B + F16 projector, Qwen25VLChatHandler | Projector loaded and generated a response, but synthetic printed text decoded as repeated punctuation with token-position warnings. Not a qualified model/handler pairing. | not measured |
| Ask group: Qwen3 Embedding (ctx1024/in480) + Qwen3 Reranker Q8 + Qwen3.5 2B | Before Qwen3 support, refused at load because `LlamaRanker` rejected rerankers with a rerank prompt template (Qwen3 Reranker has one). | 4,074,635,264 (partial) |
| Ask group: Qwen3 Embedding (ctx1024/in480) + jina-reranker-v1-tiny Q8 + Qwen3.5 2B, 12-question smoke, extractive mode | Ran fully on CUDA0 after the placement check stopped requiring a KV cache for non-causal encoders (jina reports `causal_attn = 0` and allocates none). Retrieval recall 11/12 facts; answers 0 verified claims, 8/8 answerable questions abstained, 4/4 unanswerable correctly abstained. Logged drafts show sensible claims whose quotes mostly occur verbatim in the cited chapter, but the claim text paraphrases the quote, which the extractive rule (S-30/S-34) rejects. Load 2.4 s, warmup 31.6 s, 174.4 s for 12 questions with retries. | 3,164,471,296 |

The peak column is the larger of the sampled process peak and sampled device delta above the pre-run baseline. Approximate 10 ms polling can miss short spikes. Failed and smoke runs do not establish D61 fit. The release catalog is still empty: there is no passing D93 extraction profile, no D67 vision choice, no comparable completed D63 speech run, and no D76 simultaneous answer-group or D77 sourcing check result. Do not enable automatic model selection from this report.

## Qwen3 reranker follow-up, 2026-12-18

The installed Qwen3 Reranker 0.6B Q8 reproduced the template rejection before the adapter change. With the change, a standalone rank-pooling check at 512 tokens scored three documents for each of three questions about the capitals of France and Japan and the location of a cat. The relevant document ranked first in all three cases. This checks score direction and prompt handling only. GPU placement was unconfirmed. The six-question group benchmark stopped before loading because NVML reported another compute process. D76 fit and comparative retrieval quality remain unmeasured for this group.

Group rerun on an idle GPU, same 12-question smoke and settings as the jina row: Qwen3 Embedding (ctx1024/in480) + Qwen3 Reranker Q8 + Qwen3.5 2B. All three models loaded and placement was runtime-verified. The run completed without failure, but the sampled peak was **4,131,258,368 bytes, over the 4,000,000,000-byte cap**, so the harness reported `over_budget` and exited 1. Process memory already reached 4,068,474,880 bytes at load, before any question ran. That is about 0.97 GB above the jina group. Retrieval was 11/12 facts with reciprocal rank 0.875. As with jina, 0 claims were verified: 8/8 answerable questions abstained after retries and 4/4 unanswerable questions abstained. Load 3.3 s, warmup 35.0 s, 169.7 s for 12 questions. Under the current cap, this group does not fit with the 2B answer model, and this smoke shows no retrieval gain over jina-tiny.

## Jev-style 2B decision replay, 2026-12-18

Replay 5aff1b073a934114afebdb85466ca26d re-ran the options selector of evidence study b90e09ad618b4106a7aa1b462429732f with [Jev-Style Qwen3.5 2B Decision Q4_K_M](https://huggingface.co/chaoliangUNSW/Jev-Style-Qwen3.5-2B-Decision-GGUF) at revision 2b5022c0, converted locally without the NextN block (scripts/decision_gguf.py). It used the same frozen pools, gates, shuffled order and resident group, with the trained A/B decision template instead of the 0/1 suffix. The development pilot passed first. All 360 trials (120 questions, 3 passes) completed with no failures. Both direction controls passed with margins of −3.40 and +3.10. Load 2.7 s, peak 3,136,421,888 bytes. Score with `scripts/score_decision.py`. Success means an answer whose selected quotes cover every reference quote up to whitespace, or abstention on an unanswerable question.

| Metric | Qwen3.5 2B options | Jev-style 2B options |
| --- | ---: | ---: |
| Answerable trials answered /318 | 49 | 250 |
| Answered, touching any reference fact | 42 | 107 |
| Answered, every fact at least half covered | 33 | 57 |
| Complete support /318 | 24 | 30 |
| Facts fully covered /420 | 30 | 36 |
| Unanswerable abstained /42 | 39 | 34 |
| Selected bytes, answerable | 32,551 | 157,018 |
| Median selection ms, answerable | 1,788 | 1,893 |

Paired over trials, complete support gained 9 and lost 3 (all 9 gains on D85 Alice: questions 11, 13 and 17; the losses were Babbage question 26 in all three passes). Unanswerable abstention lost 5 and gained none. By corpus, complete support went from 15 to 24 /216 on D85 and from 9 to 6 /102 on Babbage. The trained template mostly removes the original model's near-blanket abstention (269 → 68 answerable abstentions), but more than half of its new answers miss every reference fact, and it answers more negatives. This is one model and prompt on 120 questions, not an isolated training effect or a release benchmark. Neither selector is close to usable by this strict measure.

## Placement comparison, 2026-12-19

One pass per arm on the RTX 4070 Laptop, in CPU, resident, switch order. Each rebuilt separate indexes for the 12-question D85 smoke and [72 original personal-note cases](../../tests/fixtures/evaluation-notes/README.md). All used Qwen3 Embedding Q8 (1024/480), jina-tiny Q8, Qwen3.5 Q4_K_M (4096 context, 512 output), application search at eight passages and the existing extractive draft, retry and verification path. CPU retrieval uses four threads per model and leaves 4B on GPU. Switching keeps the index open, unloads both GPU retrievers before loading 4B, then unloads 4B and restores retrieval every question. A first switching trial stopped on its second query due to a stale embedding callback. The corrected trial restarted at the first question. Only complete trials count.

| Mean seconds over 84 questions unless indicated | Resident GPU 2B | CPU retrieval + GPU 4B | GPU switching 4B |
| --- | ---: | ---: | ---: |
| Initial model load, once | 2.96 | 4.22 | 1.48 |
| Book index build, once | 10.22 | 245.24 | 10.21 |
| Note index build, once | 0.57 | 6.17 | 0.56 |
| Search including reranking | 0.73 | 0.38 | 0.80 |
| Release retrieval and load answer | 0 | 0 | 2.23 |
| Draft, retries, verification and tracing | 8.03 | 8.33 | 8.31 |
| Response, books only | 17.68 | 18.01 | 19.65 |
| Response, notes only | 7.28 | 7.16 | 9.96 |
| Response, pooled | 8.76 | 8.71 | 11.35 |
| Median response, pooled | 8.64 | 5.95 | 9.23 |
| Release answer and restore retrieval | 0 | 0 | 1.21 |
| Ready for next question, pooled | 8.76 | 8.71 | 12.56 |
| Sampled peak bytes | 3,166,568,448 | 3,609,067,520 | 3,609,067,520 |

Responses include the first query and exclude initial load and index builds. Switching starts with retrieval alone. CPU retrieval averaged 0.27 s on notes versus 0.72 s resident, but 1.03 s on books versus 0.83 s resident. CPU 4B finished 0.6% faster overall than resident 2B, too close to establish a speed advantage. Switching took 29.5% longer to respond and 43.3% longer to be ready again than resident 2B. Different draft lengths and retry counts affect these comparisons. No repetitions or cache controls. The NVML guard found no contention or cap breach. Sampling targets 10 ms with observed gaps up to 99 ms. Neither experimental 4B placement satisfies the simultaneous all-GPU D76 requirement.

All three retrieved 11/12 book facts and 58/60 note facts. No book answer survived verification. A complete result requires accepted quotes covering every annotated span in the right files. This measures evidence coverage, not semantic correctness. An explicit decline is a final empty claims list. Rejected or invalid drafts can also leave no answer.

| Personal notes | Resident 2B | CPU retrieval 4B | Switching 4B |
| --- | ---: | ---: | ---: |
| Retried /72 | 64 | 52 | 51 |
| Answered /48 answerable | 5 | 17 | 17 |
| Complete evidence /48 | 4 | 14 | 15 |
| Answered incorrectly /24 unanswerable | 4 | 7 | 7 |
| Explicitly declined /24 | 10 | 15 | 15 |
| Other empty results /24 | 10 | 2 | 2 |

For example, the CPU retrieval 4B run returned the exact sentence “Samir covers Sundays.” when asked about Mondays. Source fidelity alone did not establish relevance.

### Matched short-answer control

Use MiniLM's leading BM25 note independently for each question line. All 84 line selections matched the saved reader inputs. Use the [expanded study](retrieval-benchmark.md#matched-qwen-replay) short-answer prompt, greedy decoding and standalone GGUF settings for Qwen. One numbered source makes citation selection trivial. Both parts must be exact after normalization and cite the correct file. This control bypasses application drafting and verification.

| Personal notes | MiniLM CPU | Qwen 2B | Qwen 4B |
| --- | ---: | ---: | ---: |
| Exact and cited singles /36 | 29 | 18 | 31 |
| Both parts exact and cited /12 | 9 | 2 | 8 |
| Total exact and cited /48 | 38 | 20 | 39 |
| Strict declines /24 | 13 | 2 | 0 |
| Additional literal UNKNOWN [1] /24 | — | 6 | 19 |
| Summed seconds | 1.50 | 10.95 | 16.77 |

The strict Qwen score requires UNKNOWN alone. Counting the extra citation as a formatting error gives 8/24 and 19/24 as a post hoc diagnostic. No runtime change. MiniLM time includes BM25, Qwen time excludes it, and all exclude model loading. The previous MiniLM scores are reused. These small synthetic samples do not establish performance on a real vault.

### Reproduction

Use the existing GGUF artifacts and the pinned 4B weights from the expanded study. Start with a fresh results directory and an idle GPU. Commands run locally from the repository root.

```sh
for arm in cpu resident switch; do
  .venv/bin/python -m scripts.benchmark_placement tests/tmp/placement "$arm" || exit 1
done
.venv/bin/python -m scripts.score_placement tests/tmp/placement
.venv/bin/python -m scripts.benchmark_notes_qwen tests/tmp/placement
```

Raw outputs for this comparison are local under tests/tmp/placement2. The short-answer SQLite files contain one row per question line. The placement JSONL files contain one row per case, including attempts, ranked passages and stage timings.

## Indexed excerpt selection, 2026-12-19

Replay the CPU placement run's eight indexed passages for each personal-note case, with the original combined search shared by both lines of a pair. Validate every passage against its source offsets. Select one passage per line or decline. Return the entire indexed passage as stored, including headings, punctuation and surrounding text. No generated claims, quote matching, rewriting or retries. In this small vault an indexed passage can be the whole note.

A correct selection contains the full annotated span in the right file for that line. Both lines must pass for a pair. A negative needs an explicit decline. Invalid outputs fail either kind of question. These scores measure whether the reader receives the evidence. A passage may include conflicting details or distractors. The earlier short-answer exact matches and verified quotation scores measure different tasks.

Each pass uses 84 lines across 72 cases. MiniLM scores all eight passages together on four CPU threads. Its margin is the best span's start and end logit sum minus the no-answer sum. Qwen3.5 4B Q4_K_M uses the standalone greedy settings under the 4 GB guard. It sees numbered passages and returns an ID or 0. The two identical-order passes precede a seeded shuffle of each case's passages. Each pass runs both Qwen prompts anew on every line. Gates reuse the plain calls they would retain, so their call counts and timings are offline estimates.

| Method | Decision per line |
|---|---|
| MiniLM | Return the winning passage if margin > 0, else decline |
| Qwen | Let Qwen select from all eight passages |
| Hard gate | Decline at margin ≤ 0, otherwise use plain Qwen |
| Confidence gate | Decline at margin ≤ −2, otherwise use plain Qwen. This exploratory threshold is uncalibrated |
| Adjudication | Show Qwen MiniLM's proposed ID and extracted phrase or its no-answer signal. Allow any ID or 0 |

### Reproduce the excerpt comparison

Use the completed CPU placement directory and [pinned MiniLM reader](retrieval-benchmark.md#cpu-reader-control). Choose fresh output paths. The SQLite checkpoints retain paired prompts via their inputs and hashes, raw responses, elapsed times and sampled peaks. Each JSONL export has a record per method and case. Each selected line's `excerpt.text` holds the unmodified indexed text, alongside provenance. A null excerpt with number 0 means decline. A null number means invalid.

```sh
.venv/bin/python -m scripts.benchmark_excerpts tests/tmp/placement2 tests/tmp/excerpts2.sqlite3
.venv/bin/python -m scripts.score_excerpts tests/tmp/placement2 tests/tmp/excerpts2.sqlite3 tests/tmp/excerpts-all-strict.jsonl
.venv/bin/python -m scripts.score_excerpts tests/tmp/placement2 tests/tmp/excerpts2.sqlite3 tests/tmp/excerpts-all-brackets.jsonl --brackets
```

### Excerpt results

The first two passes gave identical aggregate quality. The last two combinations below are exploratory follow-ups using the same recorded calls. They apply the indicated gate before adjudication. Each quality cell gives complete cases out of 48 answerable and correct declines out of 24 unanswerable. The ranked times average the first two passes per case, excluding retrieval, model loading and export. Calls are per 84 lines.

Strict parsing requires a bare digit from 0 to 8. Qwen frequently copied the brackets shown around passage numbers. The separate post hoc diagnostic accepts a single bracketed positive ID such as `[1]` too. Only bare 0 counts as a model decline under either parser. The diagnostic still rejects out-of-range IDs, extra words and truncated outputs.

| Method | Strict ranked | Strict shuffled | Brackets allowed ranked | Brackets allowed shuffled | Calls | Ranked ms |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM | 43 / 7 | 43 / 7 | 43 / 7 | 43 / 7 | 0 | 114 |
| Qwen | 6 / 16 | 6 / 14 | 44 / 16 | 45 / 14 | 84 | 270 |
| Hard gate | 6 / 17 | 6 / 15 | 44 / 17 | 45 / 15 | 75 | 358 |
| Confidence gate | 6 / 16 | 6 / 14 | 44 / 16 | 45 / 14 | 78 | 367 |
| Adjudication | 14 / 19 | 20 / 17 | 46 / 19 | 45 / 17 | 84 | 371 |
| Hard gate + adjudication | 14 / 21 | 20 / 20 | 46 / 21 | 45 / 20 | 75 | 345 |
| Confidence gate + adjudication | 14 / 20 | 20 / 19 | 46 / 20 | 45 / 19 | 78 | 354 |

With brackets allowed, plain Qwen and its gated variants still had three invalid lines per ranked pass and two shuffled. All adjudication outputs resolved. Hard gate plus adjudication returned all 58 available facts in ranked order (35 singles and 11 complete pairs), correctly declined 21 negatives and returned unrelated passages on three. It missed one additional fact after shuffling and returned unrelated passages on four negatives. The two ranked incomplete cases, notes-013 and notes-022, each lacked a required fact in retrieval.

The hard gate skipped nine calls, saving time relative to full adjudication. Reading all eight passages cost about 8.2 seconds per ranked pass, more than the saved Qwen time. Qwen alone was faster than every hybrid. The earlier one-note timing cannot be transferred to this workload. The 504 monitored generations peaked at 3,690,070,016 sampled bytes. These are paired offline comparisons on a small synthetic set. Confirm the parser, threshold and routing on fresh cases before drawing deployment conclusions.

## Scaled note fixtures, 2026-12-19

Prepared inputs only. The preceding excerpt comparison measured selection. It did not evaluate Qwen's ability to compose an answer or qualify an inference.

Use the [frozen expanded study downloads](retrieval-benchmark.md#round-four--expanded-sources-and-answer-generation) in `tests/tmp/expanded/` and run the following command from the repository root with a fresh output path.

```sh
.venv/bin/python -m scripts.prepare_note_vaults tests/tmp/scale-v1
```

Index only one size's `vault/` at a time. Each larger snapshot retains the previous files byte for byte. The sibling `manifest.json` records SHA-256 per file. The root `questions.jsonl` stays outside the index. Its SHA-256 is `321100b3bf9b860ae27799b0f1b4fb994e5f0d3639609a0c65c8a5f83f18e5b3`. No models or private files are needed. The generator checks the existing download digest, including the books, but uses only SQuAD article text as background. Keep generated files local.

| Snapshot | Target notes | Similar event notes | Background prose |
|---|---:|---:|---:|
| 100 | 100 | 0 | 0 |
| 500 | 100 | 200 | 200 |
| 2,000 | 100 | 950 | 950 |

Twenty fictional events each have a draft, a venue correction, a stock ledger, a delivery memo and historical usage. Other editions of the same activities have distinct identifiers and competing facts. The largest snapshot includes 900 individual paragraphs and 50 five-paragraph documents. The 200 questions stay fixed. Hold out four entire events (40 cases) for validation. The other 160 are for development. Templates recur across splits and every question names its event. This tests interference during search with explicit identifiers. It cannot establish generalization to loosely worded requests, real personal notes or long-document reasoning.

The 140 answerable cases include 20 each for lookup, paraphrase, correction, cross-note synthesis, calculation, sufficiency and conditional projection. The remaining 60 ask for omitted details. Each target event records just one of four details about opening time, opener, approval and price. The additional events record all four.

For an offline two-stage evaluation, supply the question and searchable documents only. Score evidence against all required source spans in `answers` with `scripts.retrieval_scores.answer_key`. These 220 premise references include repeated use of the same facts. Grade the natural-language response separately against `target`, which is a number, a semantic reference, or null for missing information. A projection must preserve the stated assumption. A correct answer may require arithmetic or multiple passages. A single passage per question and literal string matching cannot evaluate all cases. Keep the original selected passages available separately from any generated explanation.
