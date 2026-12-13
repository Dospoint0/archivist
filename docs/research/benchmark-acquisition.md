# Developer benchmark acquisition

Candidate metadata in [benchmark-gguf-artifacts.json](benchmark-gguf-artifacts.json) and [benchmark-audio-small-artifacts.json](benchmark-audio-small-artifacts.json) is for experiments only. It is not release catalog evidence. The GGUF batch reserves 4,317,681,856 bytes; the matched Whisper small batch reserves 973,814,339 bytes. The downloader reconciles the independent repository-wide 30,000,000,000-byte cap and reserves exact rows before streaming any artifact. Do not delete reservations after timeout; a retry reuses its row. Have an existing real `models/` directory and the developer `DOWNLOADS.md` ledger. If the ledger is missing or inconsistent, stop and reconcile rather than resetting accounting.

```sh
export TMPDIR="$PWD/tests/tmp"
.venv/bin/python scripts/fetch_benchmark_models.py docs/research/benchmark-gguf-artifacts.json --purpose 'D72 embedding, ranking, answer, extraction and vision candidates'
.venv/bin/python scripts/fetch_benchmark_models.py docs/research/benchmark-audio-small-artifacts.json --purpose 'D63 matched Whisper small speech benchmark'
```

Each command is plan-only unless `--yes` approves the exact displayed transfer. All URLs are revision-pinned and anonymous. Actual transfer verifies byte counts and SHA-256 and writes only under the repo `models/`. Never use `curl` or a model backend to bypass the ledger, including on retry. Model artifacts and ledger are local, not source-controlled. Hold `flock models/.gpu.lock` for GPU runtime commands; `CUDA_CACHE_DISABLE=1` avoids writing the driver's cache under the home directory during development.

## Provenance and licences

GGUF size/digest came from the Hugging Face model API's LFS metadata, not from the acquired payload. The model cards at the listed revisions declare [MIT for BGE small](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/tree/d32f8c040ea3b516330eeb75b72bcc2d3a780ab7) and Apache-2.0 for [Jina tiny](https://huggingface.co/gpustack/jina-reranker-v1-tiny-en-GGUF/tree/34fdafe5a08b64246bcbfdbf0b8a23f818baf8e3), [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/tree/370f27d7550e0def9b39c1f16d3fbaa13aa67728), [Qwen3 Reranker](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/tree/a02f48bb4f057028298c21fa033da2b30d7742d5), [Qwen3.5 0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) and [Qwen3.5 2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae).

Whisper small artifacts are MIT from the [CT2 conversion](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) and the [whisper.cpp distribution](https://huggingface.co/ggerganov/whisper.cpp/tree/5359861c739e955e79d9a303bcbc70fb988958b1). For the three non-LFS CT2 auxiliary files, metadata published the Git blob object IDs rather than raw SHA-256. The expected SHA-256s were computed from a separate pinned `/raw/<revision>/<file>` reference after validating length and Git object identity (`sha1(b"blob " + str(size).encode() + b"\0" + data)`), before and independently of the model-store `/resolve/` transfers:

| File | Git blob ID |
| --- | --- |
| `config.json` | `e5047537059bd8f182d9ca64c470201585015187` |
| `tokenizer.json` | `7818adb6de9fa3064d3ff81226fdd675be1f6344` |
| `vocabulary.txt` | `c9074644d9d1205686f16d411564729461324b75` |

The approved NVIDIA CUDA 12 runtime and cuBLAS packages (S-36) enable the official cu124 llama-cpp-python 0.3.19 wheel on the development machine. This exception concerns those runtime libraries, not other licences or model redistribution.
