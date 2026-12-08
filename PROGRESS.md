# Progress

Updated by the lead agent after each module passes.

| Module | Status | Implementer | Attempts | Notes |
| --- | --- | --- | --- | --- |
| Project skeleton | passed; reviewed; not committed | DSH subagent | 2 | 3/3 tests pass. Review fixes applied: Python >=3.11 (txtai), PyO3 0.30.1 (RUSTSEC-2025-0020), LICENSE (AGPL-3.0), maturin >=1.9.3 (PEP 639), single version source in Cargo.toml, test imports `_core`. Open: wheel includes `__pycache__` because there is no git repo; not committed because there is no git repo. |
| Scan and manifest | blocked: contract (Q-A, Q-D) | | | 11 blocking gaps, SCAN-1..11 |
| Model catalog and probe | blocked: contract, models (Q-A, Q-F) | | | 13 blocking gaps, CAT-* |
| PDF text converter | blocked: contract, library (Q-A, Q-D) | | | 4 blocking gaps, PDF-* plus X-3..X-6 |
| Audio converter | blocked: contract, library (Q-A, Q-D) | | | 5 blocking gaps |
| Image and scan converter | blocked: contract, model (Q-A, Q-F) | | | 4 blocking gaps; tests limited by D46 |
| Entity extraction | blocked: contract (Q-A) | | | 9 blocking gaps |
| Writers | blocked: contract (Q-A) | | | 13 blocking gaps; D8/D9 and D24 contradictions |
| Index | blocked: contract (Q-A) | | | 7 blocking gaps |
| Search | blocked: contract (Q-A) | | | 5 blocking gaps |
| Answer | blocked: contract (Q-A) | | | 6 blocking gaps |
| Verify | blocked: contract (Q-A) | | | 5 blocking gaps |
| CLI | blocked: contract (Q-A) | | | 6 blocking gaps |
| Integration tests | not started | | | after search, answer, verify |
| Evaluation set | not started | | | book candidates in docs/research/models.md |

## Research done (not decisions)

- docs/research/spec-gaps.md: 106 blocking and 50 minor gaps, 18 SPEC contradictions, with a proposed default and a proposed Python interface per module. Gaps have IDs (SCAN-1, X-3, …).
- docs/research/libraries.md: library candidates per module with licences and Python 3.14 status.
- docs/research/models.md: GGUF/whisper candidates per task with sizes, VRAM estimates and licences, plus six candidate test books.

## Dependencies awaiting owner confirmation

Approved: maturin, PyO3, pytest, Typer; pydantic v2 (D51); Rust walkdir, sha2, serde, serde_json (D52); platformdirs (D53); full txtai with torch/transformers (D49).
Still open (details in docs/research/libraries.md):
- PDF text: pypdf, pdfminer.six, pdfplumber or PyMuPDF (AGPL; 2.x pulls in onnxruntime).
- Audio: pywhispercpp (CPU wheels only; CUDA needs a source build) plus ffmpeg or PyAV for decoding.
- LLM/VLM/embeddings: llama-cpp-python (no CUDA wheel for 3.14; build from source) or the JamePeng fork (has CUDA 3.14 wheels and `rank()` for rerankers).

## Questions for the owner

- **Q-A (biggest unblocker):** owner will answer by ID. One-line defaults: docs/research/decision-sheet.md. Scan and manifest are first: SCAN-1 manifest location/format, SCAN-2 record of user-file state, SCAN-3 hash, SCAN-4 "changed", SCAN-5 "orphaned", SCAN-6 staleness, SCAN-7 extensions, SCAN-8 skipped paths, SCAN-9 how generated files are recognised, SCAN-10 edited generated files, SCAN-11 deleted generated files; cross-cutting X-1, X-3..X-9, X-11.
- ~~Q-B~~ answered: full txtai (D49).
- **Q-C (D35, D36):** this machine has an RTX 4070 Mobile (8 GB), not the RTX 3050 4 GB reference, and its NVIDIA driver isn't loaded (nvidia-smi fails). Where should fit and speed tests run? Fix the driver here and cap VRAM at 4 GB, or use a separate reference machine?
- Q-D partly answered (D51–D53); PDF, audio and LLM runtime libraries still open.
- ~~Q-E~~ answered: git initialised; Claude subagents used for all roles for now.
- **Q-F (D5, models):** does the 2 GB per-model cap mean file size or VRAM, and does a VLM's image encoder (mmproj) count? May Qwen3.5-4B (the strongest answer model that fits 4 GB) also serve as the scan converter under the answer-model exception?
- **Q-G (SPEC contradictions):** 18 are listed in spec-gaps.md §0. The most consequential: D8 vs D9 (where links for plain Markdown notes go; WRT-5), D24 vs D19/D20 (links to user notes), D41 vs the ask pipeline (embedding, reranker and answer models together; CAT-13), and the Writers contract needing an LLM for summaries and status lines (ENT-6, WRT-7).
