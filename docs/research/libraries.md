# Library candidates per module

Researcher report, 2026-12-08. **The owner chooses (D18); nothing below is a decision.**

How this was checked:
- Versions, release dates and licences come from the PyPI JSON and crates.io APIs.
- "py3.14" means `pip install --dry-run` resolved a wheel for CPython 3.14.10 on linux x86_64. `abi3` / `py3` wheels count as available.
- Hands-on checks ran in a throwaway venv under `.tmp-libres/` (deleted afterwards). The project `.venv` was not touched.
- This dev machine has nvcc 13.5 and gcc 16, but the NVIDIA driver is not loaded (`nvidia-smi` fails). **No GPU run was possible**, so every CUDA claim below comes from documentation or wheel tags, not from a test.

Licence column: all listed licences are AGPL-3.0-compatible (D31) unless marked ⚠.

## 1. Scan and manifest (Rust crates, D32/D45)

| Need | Crate | Version (date) | Licence | Pros / cons |
| --- | --- | --- | --- | --- |
| Walk | walkdir | 3.0.0 (2026-12-08); 2.5.1 is the mature line | Unlicense/MIT | Simple and ubiquitous. Single-threaded. 3.0 was released today. |
| Walk | ignore | 0.4.35 (2026-11-22) | Unlicense/MIT | ripgrep's walker. Parallel, honours .gitignore/.ignore and globs. More API to learn. |
| Walk | jwalk | 0.9.0 (2026-08-05) | MIT | Parallel (rayon) and sorted. Smaller community. |
| Hash | blake3 | 1.8.9 (2026-12-01) | CC0/Apache-2.0 | Several times faster than SHA-256. SIMD, optional multithreaded and mmap hashing. Less familiar outside Rust. |
| Hash | sha2 | 0.11.3 (2026-11-30) | MIT/Apache-2.0 | SHA-256 is universal: anyone can recompute it with `sha256sum` (useful for the D11 frontmatter hash). Slower. |
| Hash | xxhash-rust | 0.8.21 (2026-11-15) | BSL-1.0 | Fastest option, but not cryptographic. Only good as a quick "changed?" pre-check. |
| Manifest format | serde_json | 1.0.157 (2026-12-07) | MIT/Apache-2.0 | Human-readable and readable from Python's stdlib. Slower and larger on big trees. |
| Manifest format | rusqlite (bundled) | 0.43.0 (2026-11-15) | MIT | Transactional with incremental updates, and Python can read it via `sqlite3`. Adds a C build. |
| Manifest format | postcard / rmp-serde | 1.2.0 / 1.3.1 | MIT(/Apache) | Compact binary formats. Not human-readable. |
| Manifest format | redb | 5.0.1 (2026-12-02) | MIT/Apache-2.0 | Pure-Rust embedded key-value store. Python cannot read it without our own binding. |
| Manifest format | ⚠ bincode | 3.0.0 | MIT | **Avoid.** 3.0.0 is a tombstone release (`compile_error!`) under RUSTSEC-2025-0141, and the project has ceased. |
| Watch | notify (+ notify-debouncer-full) | 9.0.0 / 0.8.0 (2026-11-21) | CC0 / MIT/Apache-2.0 | The standard crate: inotify, FSEvents and ReadDirectoryChangesW. Event coalescing needs the debouncer. |
| App-data dir | dirs | 7.0.0 (2026-09-05) | MIT/Apache-2.0 | Minimal. Plain XDG / Known Folders. |
| App-data dir | directories | 6.0.0 (2025-01-12) | MIT/Apache-2.0 | `ProjectDirs` adds qualifier/org/app paths. Last release is older. |
| App-data dir | etcetera | 0.11.0 (2025-10-28) | MIT/Apache-2.0 | Can choose the XDG strategy on macOS too. |
| Glue | pyo3 / maturin / pythonize | 0.30.1 / 1.16.0 / 0.30.0 | MIT/Apache-2.0 (pythonize MIT) | **The repo pins pyo3 0.21.** That release predates Python 3.14 and works only through abi3. See Risks. |

## 2. Model probe (Python)

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| nvidia-ml-py (import name `pynvml`) | 13.615.71 (2026-09-25) | BSD | ✅ py3 | Official NVML bindings: per-GPU total/free VRAM, name, compute capability. NVIDIA only. |
| pynvml | 13.0.1 (2025-09-05) | BSD-3 | ✅ | Now a thin shim over nvidia-ml-py. No reason to use it directly. |
| psutil | 7.2.2 (2026-01-28) | BSD-3 | ✅ cp314 | RAM, CPU count and frequency. Standard choice. |
| llama_cpp `llama_supports_gpu_offload()` | (part of llama-cpp-python) | MIT | see §5 | No extra dependency. Tells you whether the build has GPU offload, but does not report VRAM. |
| amdsmi / pyamdgpuinfo | 27.2.0 / 2.1.8 | AMD custom (unclear) / GPL-3.0 | ✅ | Only needed if AMD GPUs are in scope. |
| GPUtil | 1.4.0 (2018) | MIT | sdist only | Abandoned, and shells out to nvidia-smi. Avoid. |
| Rust option: sysinfo / nvml-wrapper | 0.40.5 / 0.13.0 | MIT / MIT/Apache-2.0 | crate | Alternative if the probe moves to Rust (D45). |
| Catalog format: `tomllib` (stdlib) | 3.11+ | PSF | ✅ | No dependency. Read-only, which is fine for a shipped catalog. |
| Catalog format: PyYAML / JSON (stdlib) | 6.0.4 | MIT | ✅ cp314 | YAML is already a txtai dependency. |
| gguf (from llama.cpp) | 0.19.0 (2026-05-06) | MIT | ✅ py3 | Reads `context_length`, embedding size and quantisation straight from GGUF headers. Useful for checking catalog limits (D16). Pulls numpy and requests. |

## 3. PDF text converter (text layer, page boundaries)

Quality figures are from the py-pdf benchmark's text-extraction scores ([py-pdf/benchmarks](https://raw.githubusercontent.com/py-pdf/benchmarks/main/README.md)): pypdfium2 97%, pypdf 97%, PyMuPDF 97%, pdfminer.six 90%, pdfplumber 75%. [arXiv 2410.09871](https://ar5iv.labs.arxiv.org/html/2410.09871) also finds the differences are mostly about layout and reading order, not individual words. Every library below extracts page by page, so page markers are easy.

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| pypdf | 7.3.0 (2026-12-06) | BSD-3 | ✅ py3, pure Python | No dependencies. Has a `layout` mode. Multi-column output follows content-stream order (usually acceptable). Ligatures map through ToUnicode. Slower than the C engines. |
| pypdfium2 (PDFium) | 5.15.2 (2026-11-09) | Apache-2.0/BSD-3 | ✅ py3 binary | Top of the benchmark, fast, Chrome's engine. Plain text only, without column analysis. Bundles a binary. |
| PyMuPDF | 2.2 (2026-11-25) | AGPL-3.0 / commercial | ✅ cp311-abi3 | Fast, keeps ligatures and supports `sort=True`. Since 2.0 (2026-10-19) it bundles the layout engine for reading order and multi-column. Also pulls in onnxruntime, networkx and a layout model. The layout part is AGPL only from 1.28.2 onward ([announcement](https://pymupdf.io/blog/open-source-all-the-way-down-pymupdf4llm-goes-fully-agpl)). |
| pdfminer.six | 20260107 | MIT | ✅ py3 | Layout analysis via LAParams and `boxes_flow` handles columns. Slowest option, with lower scores. |
| pdfplumber | 0.11.11 (2026-11-21) | MIT | ✅ | Character-level control and tables. Weakest plain-text score. Depends on pdfminer and pypdfium2. |
| pdf_oxide (Rust core with Python wheel) | 0.3.78 (2026-09-08) | MIT/Apache-2.0 | ✅ cp38-abi3; also a crate | Claims to be very fast with zero panics on 3,830 PDFs (author's own benchmark). Young 0.x project. |
| kreuzberg (Rust core) | 4.10.4 (2026-09-21) | MIT | ✅ cp310-abi3 | Many formats. Heavyweight if only PDF is needed. |
| pdf-extract (crate) | 0.12.1 (2026-09-16) | MIT | crate | Pure Rust, but known to panic on unusual fonts (needs `catch_unwind`). Weaker on layout. |
| lopdf (crate) | 0.48.0 (2026-12-04) | MIT | crate | Low-level parser. Its text extraction is basic. |
| pdfium-render (crate) | 0.9.7 (2026-12-06) | MIT/Apache-2.0 | crate | PDFium quality from Rust. The pdfium binary must be shipped separately. |
| mupdf (crate) | 0.8.0 (2026-06-22) | AGPL-3.0 | crate | MuPDF quality from Rust. Requires a C build. |

## 4. Audio converter (whisper.cpp, D27)

| Library | Version (date) | Licence | py3.14 | CUDA | Pros / cons |
| --- | --- | --- | --- | --- | --- |
| pywhispercpp | 1.5.1 on PyPI (2026-08-22); v1.5.2 on GitHub (2026-11-29) | MIT | ✅ cp314 wheels, bundling whisper.cpp 1.8.5 | Only via source build (`GGML_CUDA=1 pip install git+…`); the PyPI wheels are CPU-only | Active. Segments carry `t0`/`t1` timestamps, and it accepts numpy arrays. For non-WAV input it **shells out to the `ffmpeg` CLI**. Tested here: transcribed an `.m4a` on CPU. |
| whispercpp (aarnphm) | 0.0.17 (2023-03) | Apache-2.0 | ❌ (cp38–cp311 only) | – | Abandoned. |
| whisper-cpp-python | 0.2.0 (2023-05) | MIT | ❌ sdist only | – | Abandoned. |
| whisper-rs (crate) + our own PyO3 wrapper | 0.16.0 (2026-03-12) | Unlicense | crate | `cuda` feature | Full control and fits the Rust core, but it is ML code in Rust (D28 tension) and needs custom bindings. |
| faster-whisper / ctranslate2 (not ggml) | 1.2.1 / 4.9.2 | MIT | ✅ | ✅ | No torch, but it is not whisper.cpp, so it diverges from D27/D34. Listed for reference only. |
| **Decoding:** ffmpeg CLI | system | LGPL/GPL (depends on the build) | – | – | Handles everything (m4a, mp3, …). It is an external binary that must be on PATH; it is present on this machine. |
| **Decoding:** PyAV (`av`) | 19.0.2 (2026-10-21) | BSD-3 (bundles LGPL FFmpeg libraries) | ✅ cp314 | – | Decodes in-process to numpy with no system ffmpeg needed. Large wheel. |
| **Decoding:** soundfile | 0.14.0 | BSD-3 | ✅ | – | libsndfile handles WAV, FLAC and MP3 but **not m4a/AAC**. |

## 5. Image/scan converter and answer/extraction runtime (llama.cpp, D27/D34)

| Library | Version (date) | Licence | py3.14 | CUDA | VLM / notes |
| --- | --- | --- | --- | --- | --- |
| llama-cpp-python (abetlen, upstream) | 0.3.38 (2026-11-23) | MIT | **sdist only on PyPI.** The CPU build compiled fine on 3.14 here. | Source build only (`CMAKE_ARGS=-DGGML_CUDA=on`). The prebuilt CUDA wheel index stops at 0.3.19 / cp312. | Has a generic `MTMDChatHandler` (libmtmd) plus Gemma4, Qwen2.5-VL, MiniCPM-V 2.6, Llava 1.5/1.6, Moondream and NanoLlava handlers. Embeddings work (tested). Reranking is partial: `pooling_type=LLAMA_POOLING_TYPE_RANK` exists, but `create_embedding` returns an n_embd vector with the score in element 0 and the rest uninitialised. The workaround was tested with jina-reranker-v1-tiny and ranked correctly. |
| llama-cpp-python (JamePeng fork) | 0.4.10 (2026-12-05) | MIT | ✅ cp314 wheels on GitHub Releases (not PyPI) | ✅ prebuilt cu124/126/128/130/131/132 | More MTMD handlers (image/audio/video), and `LlamaEmbedding.rank()` for bge-reranker-v2-m3 and Qwen3-Reranker ([docs](https://github.com/TAO71-AI/llama-cpp-python-JamePeng/blob/main/docs/wiki/features/embeddings-rerank.md)). Single maintainer, separate version line, installed from a URL. |
| llama-cpp-2 (crate) + our own PyO3 wrapper | 0.1.161 (2026-11-03) | MIT/Apache-2.0 | crate | `cuda` feature | Complete control, but a large custom binding, and ML code in Rust (D28 tension). txtai would not use it. |
| txtai LLM pipeline on llama.cpp | – | – | – | – | Passes extra kwargs straight to `llama.Llama(...)`, so a `chat_handler=MTMDChatHandler(...)` can be injected for a VLM. Not tested end to end. |

## 6. YAML frontmatter

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| python-frontmatter | 1.3.0 (2026-05-20) | MIT | ✅ py3 (+PyYAML) | Simple `load`/`dumps` for `---` blocks. Does not preserve formatting, which is fine for generated files. |
| ruamel.yaml (+clib) | 0.19.1 / 0.2.15 | MIT | ✅ py3 / cp314 | Round-trips while keeping order, comments and quoting. Matters for `_aliases.md`, the one file the user edits (D25). Its API is more complex. |
| PyYAML | 6.0.4 (2026-11-20) | MIT | ✅ cp314 (libyaml) | Already pulled in by txtai. YAML 1.1 quirks (e.g. `no` → False). |
| Rust: serde_yaml | 0.9.34+deprecated (2024-03) | MIT/Apache-2.0 | crate | ⚠ Deprecated and unmaintained. |
| Rust: serde_yml | 0.0.13 | MIT/Apache-2.0 | crate | ⚠ **Avoid.** Unsound and unmaintained (RUSTSEC-2025-0068). |
| Rust: serde_norway / serde_yaml_ng | 0.9.42 (2024-12) / 0.10.0 (2024-05) | MIT/Apache-2.0 / MIT | crate | Forks of serde_yaml recommended by RustSec. Few releases. |
| Rust: saphyr | 0.4.1 (2026-11-25) | MIT/Apache-2.0 | crate | Pure Rust and actively developed. Pre-1.0. |
| Rust: gray_matter | 0.3.2 (2025-07) | MIT | crate | Frontmatter parsing only. |

## 7. Index/search: txtai (D29)

| Package | Version (date) | Licence | py3.14 | Facts checked |
| --- | --- | --- | --- | --- |
| txtai | 9.15.0 (2026-11-23) | Apache-2.0 | ✅ py3 (requires ≥3.11) | **Hard-requires `torch>=2.4` and `transformers>=5.9.0`.** On 3.14 the dry-run resolves torch 2.15 plus about 15 CUDA-13 `nvidia-*` wheels. txtai's own release note says this means ≥4 GB ([NeuML](https://www.linkedin.com/posts/neuml_github-neumltxtai-all-in-one-ai-framework-activity-7460049888802746369-f-fW)). |
| **txtai_minimal** | 9.15.0 (same day) | Apache-2.0 | ✅ py3 | **Zero required dependencies, same code** (documented in txtai's `docs/install.md` under "Minimal install"). torch and transformers are imported lazily. Tested on 3.14 with no torch or transformers present: BM25 keyword search, hybrid search, `Embeddings(path=*.gguf)` through llama.cpp (bge-small GGUF), the networkx graph, and save/load all worked. Do **not** use its `[vectors]` or `[pipeline]` extras: they pull sentence-transformers or torch again. Install llama-cpp-python, faiss-cpu and the graph dependencies individually instead. It also installs the same `txtai` module, so it cannot be installed alongside `txtai`. |
| txtai Reranker pipeline | – | – | – | Built-in Reranker = Embeddings + `Similarity`, and `Similarity` is HF/torch only. **There is no llama.cpp reranker in txtai.** However, `Reranker(embeddings, similarity)` accepts any callable `similarity(query, texts) -> [(idx, score)]`; a stand-in scorer was tested without torch. A llama.cpp RANK scorer (§5) can therefore be plugged in with little glue. |
| Graph deps (`[graph]` extra) | networkx 3.7, grand-cypher 1.2.0, grand-graph 0.8.0, sqlalchemy 2.1.10, pandas 3.1.2 | BSD-3 / Apache-2.0 / MIT / BSD-3 | ✅ | No torch. networkx 3.7 requires Python ≥3.12 and excludes 3.14.1 specifically; the venv runs 3.14.10. |
| faiss-cpu (default ANN) | 1.16.1 (2026-12-04) | MIT | ✅ cp310-abi3 | Alternatives through extras: hnswlib, sqlite-vec (MIT/Apache-2.0, py3). |

## 8. Typed objects (D47)

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| pydantic v2 | 2.14.4 (2026-11-19) | MIT | ✅ (pydantic_core cp314) | Strict mode (`ConfigDict(strict=True, extra="forbid")`) gives loud errors on missing or wrong fields. Also used by FastAPI. The heaviest option. |
| msgspec | 0.23.0 (2026-11-28) | BSD-3 | ✅ cp314 | `Struct` types are very fast and strict when decoding. Construction does not validate types unless you decode. |
| attrs (+cattrs) | 26.1.0 / 26.2.1 | MIT | ✅ | Validators are opt-in for each field. |
| dataclasses (stdlib) | – | PSF | ✅ | No runtime type checking, so a wrong type would not "fail loudly" as D47 requires without extra code. |

## 9. App-data path in Python (D22)

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| platformdirs | 4.14.9 (2026-11-27) | MIT | ✅ py3 (requires ≥3.11) | The de-facto standard. Already a pywhispercpp dependency. |
| Expose the Rust `dirs`/`directories` path through PyO3 | – | – | – | One source of truth for both Rust and Python (see Risks). |

## 10. Local API for the engine (D26)

| Library | Version (date) | Licence | py3.14 | Pros / cons |
| --- | --- | --- | --- | --- |
| FastAPI + uvicorn | 0.165.2 / 0.56.0 (Dec 2026) | MIT / BSD-3 | ✅ | Pydantic-native with an OpenAPI schema for the Obsidian plugin. txtai's `[api]` extra is built on it. |
| Litestar | 2.25.0 (2026-10-18) | MIT | ✅ | msgspec-native and fast. Pulls in more dependencies. |
| Starlette alone, or aiohttp (+ jsonrpcserver) | 1.10.0 / 3.14.5 | BSD-3 / Apache-2.0+MIT | ✅ | Minimal. Can also listen on a Unix socket. More hand-written code. |

## Conflicts and risks

1. **txtai vs D34 (torch).** `pip install txtai` installs torch, transformers and CUDA-13 libraries.
   - `txtai_minimal` avoids this and was confirmed working on 3.14 for keyword, vector (GGUF) and graph search.
   - The cost: the owner must choose `txtai_minimal` over `txtai`, and dependencies must be pinned one by one, because the extras pull torch back in.
2. **Reranker gap (D29/D34).** txtai has no llama.cpp reranker.
   - It needs custom glue: a scorer object passed to txtai's `Reranker`, backed by llama-cpp-python RANK pooling.
   - Upstream llama-cpp-python supports RANK only through a workaround (read element 0). The JamePeng fork has a proper `rank()`.
3. **No CUDA wheel for llama-cpp-python on PyPI/3.14.** Upstream is sdist-only, and its CUDA index stops at cp312 / 0.3.19.
   - Options: compile from source with the CUDA toolkit on every machine, or use the JamePeng fork's cp314 CUDA wheels (a different project and version line).
   - Build risk: gcc 16 is the default host compiler here. nvcc 13.5 did compile a trivial sm_86 kernel, and gcc-15 is also installed. CUDA 13 wheels need a recent driver.
4. **pywhispercpp is CPU-only on PyPI.** CUDA requires a source build.
   - It and llama-cpp-python each bundle their own libggml (different versions). Loading both in one process worked on CPU; **co-loading with CUDA is untested**.
   - Non-WAV audio needs the `ffmpeg` CLI on PATH, or decoding through PyAV.
5. **Python 3.14 is fine.** Every key library resolves on 3.14 and no other Python version is needed.
   - Exceptions are only abandoned alternatives (whispercpp, whisper-cpp-python, GPUtil) and extractous (<3.14).
   - Inconsistency: `pyproject.toml` declares `requires-python >=3.9`, but the candidates need ≥3.11 (txtai, platformdirs, FastAPI) and numpy 2.5 / networkx 3.7 need ≥3.12.
6. **PyO3 0.21 is pinned in `Cargo.toml`.** It predates Python 3.14 and builds only through `abi3-py39`. The current release is 0.30.1.
7. **Rust crates to avoid:**
   - `serde_yaml`: deprecated.
   - `serde_yml`: unsound (RUSTSEC-2025-0068).
   - `bincode` 3.0.0: tombstone release (RUSTSEC-2025-0141).
   - `walkdir` 3.0.0: brand-new major version; 2.5.1 is the proven line.
8. **App-data path mismatch (D22).**
   - On Windows, Rust `dirs` returns Roaming AppData while `platformdirs.user_data_dir` defaults to Local AppData.
   - `directories::ProjectDirs` also adds org/qualifier segments.
   - Rust and Python must take the path from one side only.
9. **PyMuPDF 2.x.**
   - Licence is fine: AGPL, compatible with D31.
   - It now pulls onnxruntime, networkx and a layout model, which goes beyond "text-layer extraction".
   - Earlier PyMuPDF-Layout builds (before 1.28.2) were PolyForm Noncommercial, so pin a version at or after that change.
10. **No licence incompatibilities found.** GPL-3.0 parts (nvitop, pyamdgpuinfo) are AGPL-combinable. The amdsmi licence text is unclear and needs a check if AMD is in scope.
