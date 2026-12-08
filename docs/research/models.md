# Model catalog candidates and evaluation books (research, not a decision)

Researched 2026-12-08 for D3, D5, D16, D27/D34, D35–D37, D41, D31, D39/D42. **The owner chooses.** File sizes are exact (read from the Hugging Face API). VRAM figures are **estimates**: weights + f16 KV cache at the stated context + ~0.3–0.5 GB compute buffer. None of them were measured on the reference machine (no weights were downloaded). Budget on the 4 GB RTX 3050 laptop GPU: assume **about 3.5 GB usable** after the CUDA context and the desktop take their share.

KV cache per token = 2 × attention layers × KV heads × head dim × 2 bytes. Values were computed from each model's `config.json`.

## 0. Runtime facts that affect every table

| Item | Finding |
| --- | --- |
| llama-cpp-python (MIT) | Actively maintained again: v0.3.38 came out 2026-11-23, and `main` vendors a current llama.cpp. A generic `MTMDChatHandler` handles any GGUF + mmproj that has an embedded chat template, and there is a dedicated `Gemma4ChatHandler`. The README example uses a Qwen3.5 GGUF. ([PyPI](https://pypi.org/project/llama-cpp-python/), [README](https://github.com/abetlen/llama-cpp-python)) |
| Reranking in llama-cpp-python | llama.cpp supports `LLAMA_POOLING_TYPE_RANK` (bge-reranker-v2-m3, Qwen3-Reranker, jina-v1). Upstream exposes only `pooling_type=` plus `Llama.embed()`: the score is the first value of the pooled output, so this needs a small wrapper that must be verified. The JamePeng fork adds `LlamaEmbedding.rank()`. ([fork docs](https://github.com/TAO71-AI/llama-cpp-python-JamePeng/blob/main/docs/wiki/features/embeddings-rerank.md)) |
| txtai 9.15 (Apache-2.0) | Has llama.cpp vectors (`vectors/dense/llama.py`) and llama.cpp LLM pipelines. Its `Reranker` pipeline wraps a `Similarity` (transformers/cross-encoder) pipeline, **not llama.cpp**. A GGUF reranker therefore needs glue code (decision for the owner, D18). |
| whisper.cpp | v1.9.6 (2026-11-23), MIT. Python binding: `pywhispercpp` 1.5.1 (MIT). CUDA needs a source build with `GGML_CUDA=1` (verify). |
| Thinking defaults | Qwen3.5 and Granite 4.2 **think by default**. For answering and extraction, use `enable_thinking=False`. NuMind reports that small models in thinking mode fall into repetition loops and produce invalid JSON (see §5). |
| Spec ambiguity (D5) | It is unclear whether the "2 GB cap" means file size or VRAM, and whether a VLM's mmproj counts toward the cap. This decides whether Qwen3.5-2B (1.28 GB LLM + 0.67 GB mmproj) or PaddleOCR-VL (0.94 + 0.88 GB) fits. **Owner to decide.** |

## 1. Speech-to-text (whisper.cpp ggml)

Repo: [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) (distil models: distil-whisper/*-ggml). Input window is 30 s; whisper.cpp slides over long audio. Memory figures come from the whisper.cpp README (CPU/GPU memory at fp16). WER on LibriSpeech test-clean / test-other comes from the HF model cards (model-index). "Avg" is the Open-ASR-style short-form average from the [distil-large-v3.5 card](https://huggingface.co/distil-whisper/distil-large-v3.5).

| Model | Quant / file | Mem (README) | Languages | WER LS clean / other | Note |
| --- | --- | --- | --- | --- | --- |
| tiny / tiny.en | f16 78 MB; q5_1 32 MB | ~273 MB | multi / en | 7.5 / 17.2 (tiny); 8.4 / 14.9 (tiny.en) | Minimum viable; poor on names. |
| base / base.en | f16 148 MB; q5_1 60 MB | ~388 MB | multi / en | 5.0 / 12.8 (base); – / 12.8 (base.en) | Cheap fallback. |
| small / small.en | f16 488 MB; q8_0 264 MB | ~852 MB | multi / en | 3.4 / 7.6 (small) | Good CPU-only option. |
| medium / medium.en | f16 1.53 GB; q5_0 539 MB | ~2.1 GB | multi / en | 2.9 / 5.9 (medium) | Slower than turbo and less accurate. |
| **large-v3-turbo** | f16 1.63 GB; **q8_0 874 MB**; q5_0 574 MB | ~2 GB f16 (est.), ~1.2 GB q8 (est.) | multi (99) | 2.10 / 4.24; avg 7.25; long-form avg 8.82 | Best fit for 4 GB. Long-form is better than the distil models. |
| large-v3 | f16 3.10 GB (**over the 2 GB cap**); q5_0 1.08 GB | ~3.9 GB f16 | multi | 2.01 / 3.91; avg 7.14 | Use q5_0 only; small gain over turbo, much slower. |
| distil-large-v3.5 | f16 1.52 GB ([repo](https://huggingface.co/distil-whisper/distil-large-v3.5-ggml)) | ~2 GB (est.) | **English only** | 2.37 / 5.04; avg 7.10; long-form 10.04 | Fast, but long-form is worse than turbo. |
| distil-large-v3 / distil-small.en | 1.52 GB / 336 MB | – | English only | 2.54 / 5.19 (v3) | Older. |

Licences: OpenAI Whisper is MIT on GitHub; the HF cards say Apache-2.0 (tiny…medium) or MIT (turbo). Distil-Whisper is MIT. All are compatible with AGPL. Out of scope under D27 but available in llama.cpp: Qwen3-ASR-0.6B/1.7B GGUF, granite-speech-4.1/5.0 GGUF, and Gemma 4 E2B/E4B audio input.

## 2. Embeddings (GGUF, llama.cpp)

"Input limit" is the D16 chunker input. MTEB eng v1 and v2 are different suites and cannot be compared.

| Model | HF GGUF repo | Quant / file | Est. VRAM | Input limit | Dim | Licence | Quality (source) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bge-small-en-v1.5 (33M) | CompendiumLabs/bge-small-en-v1.5-gguf | q8_0 37 MB | <0.2 GB | **512** | 384 | MIT | MTEB v1 62.17 (card). Minimum viable; 512 limit forces small chunks. |
| nomic-embed-text-v1.5 (137M) | nomic-ai/nomic-embed-text-v1.5-GGUF | Q8_0 146 MB / f16 274 MB | ~0.3 GB | 2048 native, 8192 with RoPE scaling | 768 (MRL→64) | Apache-2.0 | MTEB v1 62.28 ([card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)). Needs `search_query:`/`search_document:` prefixes. |
| nomic-embed-text-v2-moe (305M) | nomic-ai/nomic-embed-text-v2-moe-GGUF | Q8_0 512 MB | ~0.6 GB | **512** | 768 (MRL→256) | Apache-2.0 | BEIR 52.86, MIRACL 65.80 (card) |
| EmbeddingGemma 2 (text 270M) | ggml-org/embeddinggemma-2-GGUF | Q8_0 310 MB (+mmproj only for images) | ~0.4 GB | 8192 | 768 (MRL 512/256/128) | **Apache-2.0** (v1 300m was Gemma Terms) | MTEB eng v2 68.46, MMTEB 61.36 ([card](https://huggingface.co/google/embeddinggemma-2)). New; verify the llama.cpp text path. |
| snowflake-arctic-embed-l-v2.0 (568M) | Casual-Autopsy/snowflake-arctic-embed-l-v2.0-gguf (third-party) | q8_0 635 MB | ~0.8 GB | 8192 | 1024 (MRL→256) | Apache-2.0 | BEIR 55.6 (card; bge-m3 48.8 on the same table) |
| bge-m3 (568M) | gpustack/bge-m3-GGUF | Q8_0 635 MB | ~0.8 GB | 8192 | 1024 | MIT | MMTEB 59.56 (Qwen3-Emb card table) |
| **Qwen3-Embedding-0.6B** | Qwen/Qwen3-Embedding-0.6B-GGUF (official) | Q8_0 639 MB / f16 1.20 GB | ~0.9–1.4 GB @8k | 32k | 1024 (MRL 32–1024) | Apache-2.0 | **MTEB eng v2 70.70**, MMTEB 64.33 ([card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)). Last-token pooling; instruction prefix on queries. |
| Qwen3-Embedding-4B (6–8 GB tier) | Qwen/Qwen3-Embedding-4B-GGUF | Q4_K_M 2.50 GB (**over the 2 GB cap**) | ~3 GB | 32k | 2560 | Apache-2.0 | MTEB eng v2 74.60 (card) |

## 3. Reranker (GGUF, llama.cpp rank pooling)

| Model | HF GGUF repo | Quant / file | Est. VRAM | Input limit (query+doc) | Licence | Quality (source) |
| --- | --- | --- | --- | --- | --- | --- |
| jina-reranker-v1-tiny-en (33M) | gpustack/jina-reranker-v1-tiny-en-GGUF | Q8_0 37 MB | <0.2 GB | 8192 (ALiBi) | Apache-2.0 | BEIR(17) nDCG@10 48.54 ([card](https://huggingface.co/jinaai/jina-reranker-v1-tiny-en)). Minimum viable. |
| bge-reranker-v2-m3 (568M) | gpustack/bge-reranker-v2-m3-GGUF | Q8_0 636 MB / Q4_K_M 438 MB | ~0.8 GB | 8192 (XLM-R; trained on shorter) | Apache-2.0 | MTEB-R 57.03 (Qwen3-Reranker card) |
| **Qwen3-Reranker-0.6B** | ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF | Q8_0 639 MB | ~1.1 GB @4k | 32k | Apache-2.0 | MTEB-R 65.80, MMTEB-R 66.36 ([card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)). **Use the ggml-org conversion**: early third-party GGUFs (mid-2025) were made before llama.cpp rank support and are reported to give wrong scores. |
| Qwen3-Reranker-4B (6–8 GB tier) | gorse-io/Qwen3-Reranker-4B-GGUF | Q4_K_M 2.50 GB (**over the 2 GB cap**) | ~3 GB | 32k | Apache-2.0 | MTEB-R 69.76 (card) |
| ✗ jina-reranker-v2-base / v3 / v3.5 | jinaai/jina-reranker-v3(.5)-GGUF | Q8 640 MB | – | – | **CC-BY-NC-4.0: excluded** | – |

## 4. Answer model (grounded answering, exact quoting)

The context column assumes 8k tokens (retrieved passages plus the prompt). The vision column says whether the same file can also do OCR (D41: one model loaded at a time).

| Model | HF GGUF repo | Quant / file | KV/token | Est. VRAM @8k | Max ctx | Licence | Quality note (source) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-2B (min viable) | unsloth/Qwen3.5-2B-GGUF | Q8_0 2.01 GB / Q4_K_M 1.28 GB | 12 KB (hybrid DeltaNet) | ~2.5 / ~1.8 GB | 262k | Apache-2.0 | IFEval/benchmarks on the [card](https://huggingface.co/Qwen/Qwen3.5-2B). Has vision (mmproj 0.67 GB). |
| Granite-4.1-3B | ibm-granite/granite-4.1-3b-GGUF | Q4_K_M 2.10 GB / Q8_0 3.62 GB | 80 KB | ~3.0 GB (2.75 with q8 KV) | 128k | Apache-2.0 | IFEval 82.3, MMLU-Pro 49.8 ([card](https://huggingface.co/ibm-granite/granite-4.1-3b)). Trained for RAG; IBM also ships RAG/citation LoRAs (granitelib-rag). Granite 4.2-3B (Aug 2026, 2.24 GB) is a reasoning variant. |
| Ministral-3-3B-Instruct-2512 | mistralai/Ministral-3-3B-Instruct-2512-GGUF | Q4_K_M 2.15 GB (+mmproj 0.84 GB) | 104 KB | ~3.3 GB (~2.9 @4k) | 256k | Apache-2.0 | ⚠ Vectara hallucination rate **24.2%**, answer rate 74.3% ([leaderboard](https://github.com/vectara/hallucination-leaderboard)). Poor grounding. |
| Qwen3-4B-Instruct-2507 | unsloth/Qwen3-4B-Instruct-2507-GGUF | Q4_K_M ~2.5 GB | 144 KB | **~4.0 GB: does not fit @8k**; ~3.1 @4k with q8 KV | 262k | Apache-2.0 | Qwen3-4B hallucination rate 5.7% (Vectara). Proven but KV-heavy. |
| **Qwen3.5-4B** (best realistic fit for 4 GB) | unsloth/Qwen3.5-4B-GGUF | Q4_K_M 2.74 GB / IQ4_XS 2.48 GB | **32 KB** | ~3.45 GB (tight) / ~3.2 GB | 262k | Apache-2.0 | IFEval 89.8, MMLU-Pro 79.1, LongBench v2 50.0 ([card](https://huggingface.co/Qwen/Qwen3.5-4B)). Native VLM (mmproj 0.67 GB): OCRBench 85.0, OmniDocBench1.5 86.2. Not on Vectara yet. |
| Gemma 4 E4B / E2B | unsloth/gemma-4-E4B-it-GGUF, …E2B… | E4B Q4_K_M 4.98 GB; E2B Q4_K_M 3.11 GB | small (512-token sliding window plus shared KV) | ? About half of each file is per-layer embeddings, which llama.cpp should keep in host RAM (**unverified**; RAM is 8 GB). | 128k | **Apache-2.0** (Gemma 4, not Gemma Terms) | MMLU-Pro 69.4 / 60.0 ([model card](https://gemma.ai/models/gemma-4/model-card.md)). Vision + audio. Gemma-3-4b hallucination rate 6.4% (Vectara). Fit must be measured. |
| 6–8 GB: Qwen3.5-9B | unsloth/Qwen3.5-9B-GGUF | Q4_K_M 5.68 GB | 32 KB | ~6.4 GB | 262k | Apache-2.0 | IFEval 91.5, MMLU-Pro 82.5 (card) |
| 6–8 GB: Granite-4.1-8B | ibm-granite/granite-4.1-8b-GGUF | Q4_K_M ~5.3 GB | 160 KB | ~7.0 GB (6.4 with q8 KV) | 128k | Apache-2.0 | IFEval 87.1, ArenaHard 69.0 (card) |

## 5. Entity extraction (structured JSON)

JSON validity can be **guaranteed** with llama.cpp grammar / JSON-schema constrained decoding (`response_format` with a schema in llama-cpp-python). The remaining risk is field accuracy, not syntax. Turn thinking off.

| Model | GGUF repo | Quant / file | Est. VRAM @8k | Licence | Note (source) |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B (min viable) | unsloth/Qwen3.5-0.8B-GGUF | Q8_0 812 MB | ~1.1 GB | Apache-2.0 | Untested for extraction; D37 requires measured parity. |
| Qwen3.5-2B | unsloth/Qwen3.5-2B-GGUF | Q8_0 2.01 GB | ~2.5 GB | Apache-2.0 | Same family as the Qwen3.5-4B answer candidate. |
| Granite-4.1-3B | ibm-granite/granite-4.1-3b-GGUF | Q4_K_M 2.10 GB | ~3.0 GB | Apache-2.0 | BFCL v3 60.8 (tool/JSON calling, card) |
| NuExtract-2.0-2B | numind/NuExtract-2.0-2B-GGUF | Q4_K_M 986 MB (+mmproj 1.34 GB) | ~1.5 GB | MIT (base Qwen2-VL-2B, Apache) | Extraction-specialised, 2025. |
| **NuExtract3** (Qwen3.5-4B fine-tune) | numind/NuExtract3-GGUF | Q4_K_M 2.78 GB (+mmproj 0.68 GB) | ~3.45 GB | Apache-2.0 | NuMind extraction benchmark: **0.651** vs gemma-4-E4B 0.538, Qwen3.5-4B 0.417, Ministral-3-3B 0.240. Failures are mostly thinking loops ([card](https://huggingface.co/numind/NuExtract3)). Vendor benchmark, not independent. |
| 6–8 GB: Qwen3.5-9B / Granite-4.1-8B | as in §4 | 5.3–5.7 GB | 6.4–7 GB | Apache-2.0 | – |

⚠ NuExtract-2.0-4B and anything else built on **Qwen2.5-VL-3B** inherit the Qwen *Research* licence (non-commercial), even though NuExtract labels it MIT. Excluded.

## 6. Vision-language / OCR for scans and handwriting (GGUF + mmproj)

Handwriting evidence is thin. The only independent handwriting benchmark found is [WildHandBench](https://arxiv.org/abs/2608.22959) (2026-08; 500 handwritten documents). Its best model scores 71.85 overall and humans 77.09. Small specialists score about 54 overall; DeepSeek-OCR2 scores 9.5. Small general VLMs (Qwen3.5-2B/4B, Qwen3-VL) were **not** evaluated. D46 already skips handwriting tests.

| Model | GGUF repo | Files (LLM + mmproj) | Est. VRAM | Licence | llama.cpp | Quality / handwriting note |
| --- | --- | --- | --- | --- | --- | --- |
| Granite-Docling-258M (min viable, printed) | ibm-granite/granite-docling-258M-GGUF | 332 + 190 MB | ~0.8 GB | Apache-2.0 | yes | Printed documents to DocTags. Not designed for handwriting. |
| MiniCPM-V-4.7-1B | openbmb/MiniCPM-V-4.7-1B-gguf | Q4_K_M 672 MB + mmproj | ~1.2 GB (est.) | Apache-2.0 (now) | yes | General VLM; no handwriting numbers found. |
| GLM-OCR (0.9B) | ggml-org/GLM-OCR-GGUF | Q8_0 950 + 484 MB | ~1.7 GB | MIT | yes (needs a specific prompt) | OmniDocBench v1.5 94.6. WildHandBench overall 54.06, text edit 54.2 (lower is better). |
| PaddleOCR-VL-1.8 (0.9B) | PaddlePaddle/PaddleOCR-VL-1.8-GGUF | 936 + 882 MB | ~2.1 GB | Apache-2.0 | yes (needs a specific prompt) | **Best small model on handwriting**: v1.6 scored WildHandBench 54.21, text edit 41.5. ⚠ The layout stage (PP-DocLayoutV4) is a separate PaddlePaddle model, not in the GGUF. Full pages via llama.cpp alone are outside its training regime. |
| Qwen3-VL-2B-Instruct | Qwen/Qwen3-VL-2B-Instruct-GGUF (official) | Q4_K_M 1.11 GB + Q8 mmproj 445 MB | ~2.2 GB @4k | Apache-2.0 | yes | OCRBench 79.2, OmniDocBench1.5 65.9 (Qwen3.5-2B card). Superseded by Qwen3.5-2B. |
| **Qwen3.5-2B** | unsloth/Qwen3.5-2B-GGUF | Q4_K_M 1.28 GB + F16 668 MB | ~2.3 GB | Apache-2.0 | yes (MTMD) | OCRBench 84.5/85.4, OmniDocBench1.5 79.8/80.9, CC-OCR 72.9/75.8 (two modes, card) |
| Qwen3.5-4B (if it is also the answer model) | unsloth/Qwen3.5-4B-GGUF | 2.74 GB + 672 MB (**over the 2 GB cap** unless the answer-model exception applies) | ~3.7 GB (tight; Q4 mmproj or IQ4_XS LLM to fit) | Apache-2.0 | yes | OCRBench 85.0, OmniDocBench1.5 86.2, CC-OCR 76.7 (card) |
| 6–8 GB: Qwen3.5-9B / Gemma 4 E4B | unsloth/… | 5.68 + 0.92 GB / 4.98 + 0.99 GB | ~7 GB / ? | Apache-2.0 | yes | Qwen3.5-9B OCRBench 89.2. Gemma 4 E4B OmniDocBench edit 0.181 and lists handwriting as a capability. |

## 7. Licence red flags (D31)

| Model / family | Licence | Problem |
| --- | --- | --- |
| Llama 3.x (e.g. Llama-3.2-3B) | Llama community licence | Acceptable-use policy pass-through, "Built with Llama" attribution, 700M-MAU clause. Not OSI. |
| Gemma 3, EmbeddingGemma-300m (v1) | Gemma Terms of Use | Use restrictions pass downstream. (Gemma 4 and EmbeddingGemma 2 are Apache-2.0.) |
| Qwen2.5-VL-3B and derivatives (NuExtract-2.0-4B, Nanonets-OCR-s, …) | Qwen Research licence | Non-commercial. |
| jina-embeddings-v5-text, jina-reranker-v2/v3/v3.5 | CC-BY-NC-4.0 | Non-commercial. |
| LiquidAI LFM2 / LFM2.5 (incl. VL) | LFM Open License v1.0 | Revenue-threshold commercial restriction. |
| HunyuanOCR | Tencent Hunyuan community licence | Territory and use restrictions. |
| OK | Apache-2.0: Qwen3/3.5, Granite, Ministral 3, Gemma 4, PaddleOCR-VL, nomic, arctic, bge-reranker, MiniCPM-V 4.7. MIT: Whisper, distil-whisper, bge, GLM-OCR, Phi-4-mini, NuExtract-2.0-2B. | Apache-2.0 → AGPL-3.0 is one-way compatible; MIT is fine. |

## Task B — evaluation books (D39, D42)

Word counts were measured on the Gutenberg plain text between the START/END markers. They include the table of contents and captions, so true counts are slightly lower. Every book listed here has a LibriVox recording (checked through the LibriVox API).

| Type | Book | Gutenberg | LibriVox | Chapters | ≈ Words | Entities / note |
| --- | --- | --- | --- | --- | --- | --- |
| Famous | *Alice's Adventures in Wonderland*, Carroll, 1865 | [#11](https://www.gutenberg.org/ebooks/11) | [12 sections, 2:59](https://librivox.org/alices-adventures-in-wonderland-by-lewis-carroll/) | 12 | 26.5k | Alice, Queen of Hearts, Duchess, Cheshire Cat; trial, croquet. Heavily memorised by LLMs (good memory control). |
| Famous | *The Wonderful Wizard of Oz*, Baum, 1900 | [#55](https://www.gutenberg.org/ebooks/55) | [25 sections, 3:45](https://librivox.org/the-wonderful-wizard-of-oz/) | 24 | 39.6k | Dorothy, Scarecrow, Wicked Witch of the West; Emerald City, Munchkins, Quadlings. Rich travel chain; reads as a "quest log". |
| Famous | *Strange Case of Dr Jekyll and Mr Hyde*, Stevenson, 1886 | [#43](https://www.gutenberg.org/ebooks/43) | [Version 2, 10 sections, 2:50](https://librivox.org/the-strange-case-of-dr-jekyll-and-mr-hyde-by-robert-louis-stevenson-2) | 10 | 25.6k | Utterson, Lanyon, Poole, Carew murder. Chapters are uneven: the last one is long. |
| Obscure | *The Rose and the Ring*, Thackeray, 1855 | [#897](https://www.gutenberg.org/ebooks/897) | [20 sections, 3:13](https://librivox.org/the-rose-and-the-ring-by-william-makepeace-thackeray/) | Prelude + 19 | 29.5k | Giglio, Bulbo, Angelica, Rosalba, Fairy Blackstick, Gruffanuff, Hogginarmo; Paflagonia, Crim Tartary; battle, coronations. Many aliases (good for D21). |
| Obscure | *Queen Zixi of Ix*, Baum, 1905 | [#55737](https://www.gutenberg.org/ebooks/55737) | [25 sections, 3:54](https://librivox.org/queen-zixi-of-ix-by-l-frank-baum/) (also [v2](https://librivox.org/queen-zixi-of-ix-or-the-story-of-the-magic-cloak-by-l-frank-baum/)) | 25 | ~38k (39.1k incl. front matter) | Bud, Fluff, Zixi, Tullydub, Aunt Rivette, Roly-Rogues; Noland, Ix; magic cloak passes between owners (good test of the "latest state" in D19). |
| Obscure | *The Gold of Fairnilee*, Lang, 1888 | [#21934](https://www.gutenberg.org/ebooks/21934) | [13 sections, 1:52](https://librivox.org/the-gold-of-fairnilee-by-andrew-lang/) | 13 | 14.6k | Randal, Jean, the Fairy Queen; Fairnilee, Flodden. Shortest book, fewest entities. |

Alternates: *The Enchanted Island of Yew* (Baum; [#518](https://www.gutenberg.org/ebooks/518); 27 chapters, about 37k words; [LibriVox 15 sections](https://librivox.org/the-enchanted-island-of-yew-by-l-frank-baum/), which do not map 1:1 to chapters). *Prince Prigio* (Lang; [#21935](https://www.gutenberg.org/ebooks/21935); 18 chapters, about 18k words) is a good fit but **no LibriVox recording was found**, only commercial TTS, so it fails D42. "Obscure" Baum and Thackeray texts are still in training data. Check obscurity by asking the answer model closed-book questions before choosing.

## Sources (main)

Model cards on huggingface.co for every repo named above (sizes from `api/models/<repo>/tree/main`). [whisper.cpp README](https://github.com/ggml-org/whisper.cpp). [distil-large-v3.5 card](https://huggingface.co/distil-whisper/distil-large-v3.5). [Vectara hallucination leaderboard](https://github.com/vectara/hallucination-leaderboard) (updated 2026-11-30). [WildHandBench](https://arxiv.org/abs/2608.22959). [llama.cpp multimodal docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md). [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card.md). [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). [NuExtract3](https://huggingface.co/numind/NuExtract3). [LibriVox API](https://librivox.org/api/info).
