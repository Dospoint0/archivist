# Intern passage review and release checks

The 2026-12-20 fixed preset uses `intern_all_check`. It retains the [CPU retrieval, reader and excerpt contracts](no-switch.md) from the previous preset. The [complex replay](complex-v1.md) explains the tradeoff. On the original direct trials the policy found 39/48 clean answers and correctly declined 24/24 missing questions. On scaled direct trials it scored 310/360 versus 312/360 for Qwen. It rejected 48 more incomplete complex inputs while admitting eight more complete ones. These are [frozen policy comparisons](reviewer-order.md), separate from live CLI checks.

## Execution

1. Search once. TinyRoBERTa and DeBERTa each propose a passage. If either lacks a positive span, decline. Both readers stay on CPU.
2. If they disagree, close Intern, check free GPU memory, load Qwen3.5 4B, and request a shortlist using the TinyRoBERTa hint. Prefer the DeBERTa proposal if endorsed, then TinyRoBERTa. Close Qwen and restore Intern even on a rejected shortlist. Cleanup failure prevents further GPU loading.
3. Intern checks only the agreed or shortlisted passage. Require a positive yes-minus-no logit margin immediately before the decision marker. Check direction controls, tokenizer agreement, reserved markers, finite logits and the 3,584-token input budget. There is no fallback on failure. Each passing line returns an indexed excerpt with a citation. Generated reasoning remains experimental.
4. The release verifies 25 files. The existing answer bundle adds the [Intern GGUF](https://huggingface.co/yeaay/Intern-Decision-4B-GGUF/tree/096d322bdcad37bd69f7db54bedb8bd6671449bf) and four [official assets](https://huggingface.co/internlm/Intern-Decision-4B/tree/38c9dafbbef52dd04bae943c0c6ac918419adfd5). The prompt is read as a literal from verified data. No downloaded Python executes. The pinned llama.cpp loader receives one GGUF at a time.

The model files use the OS page cache through llama.cpp's default file mapping. Pages can be evicted under host memory pressure. This avoids requiring locked memory or a second copy in shared memory. Only Intern remains loaded between questions. Chat amortizes setup and reader loading. Reader disagreement can still incur two model loads per line.

## Reproduce on an idle GPU

After setup, point `ARCHIVIST_MODELS_DIR` at the absolute model directory. Choose an unused output directory under `tests/tmp`.

```sh
ARCHIVIST_MODELS_DIR="$PWD/models" .venv/bin/python -m scripts.benchmark_intern_gate tests/tmp/intern-check
```

The monitored worker uses a temporary vault, syncs one synthetic note, checks retrieval twice with an absent question between, and forces two wide reviews followed by positive Intern checks. It holds the study GPU lock, rejects concurrent compute and checks the larger of process memory and device increase against 4,000,000,000 bytes. The timings for forced reviews isolate the two GPU loads, shortlist and support check. The synthetic note cannot establish general QA accuracy or a worst-case peak for every input.

## Isolated RTX 4070 Laptop run, 2026-12-20

All 25 files verified. Sync, two exact answers, an abstention and two forced swaps passed. NVML reported no problems in 5,472 samples. The observed peak was **3,606,970,368 bytes** attributable to the workload (process peak 3,600,809,984, device peak 3,956,146,176, baseline 349,175,808). Sampling targeted 10 ms with a maximum gap of 92.6 ms. First ask after sync took 12.01 s, missing detail 0.32 s and repeated ask 0.42 s. These timers exclude initial store verification and sync.

| Forced review | Load Qwen | Shortlist | Restore Intern | Controls and check | Total |
|---|---:|---:|---:|---:|---:|
| First | 3.13 s | 0.16 s | 3.76 s | 1.17 s | 8.22 s |
| Second | 4.28 s | 0.16 s | 2.92 s | 1.36 s | 8.72 s |

Both returned passage 1 with a positive margin of 6.57. Earlier diagnostics on a shared GPU took 13–21 s per forced review. Those runs are excluded from isolated fit evidence. The local isolated logs are under `tests/tmp/intern-isolated/`.
