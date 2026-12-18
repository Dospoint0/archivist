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
