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
