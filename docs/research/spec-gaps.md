# SPEC.md gap review — what the owner must decide before per-module briefs

Reviewer: spec-gaps (read-only review of SPEC.md D1–D48, AGENTS.md, pyproject.toml, Cargo.toml, scripts/run_hidden_tests.py, tests/test_project_skeleton.py). No implementation code or hidden tests were opened. 2026-12-08.

**Nothing in this report is a decision.** Every "Proposed default" and every interface block is a PROPOSAL for the owner to confirm, reject or replace. Once the owner decides, each answer becomes the next D-number in SPEC.md.

How to read a gap:

- **BLOCKING**: a test writer or implementer would have to guess, and a wrong guess changes observable behaviour, file bytes or the public interface.
- **MINOR**: a sensible default exists and can be confirmed later without breaking tests written against it.
- IDs (SCAN-1, CAT-4, …) are stable so the owner can answer them by ID.

Facts about the repository used as context (not decisions): the Python package is `archivist`; the Rust extension is `archivist._core` (maturin, PyO3 0.21, abi3-py39); the CLI entry point is `archivist.cli:app` (Typer); pyproject says `requires-python >=3.9`; hidden tests run per directory as `hidden_tests/<module>/`.

---

## Summary

| Module (build order) | BLOCKING | MINOR | Also blocked by (cross-cutting) |
| --- | --- | --- | --- |
| Scan and manifest | 11 | 5 | X-1, X-3, X-7, X-11 |
| Model catalog and probe | 13 | 2 | X-1, X-2, X-12, X-13, X-14 |
| PDF text converter | 4 | 4 | X-3 to X-6, X-8, X-9, X-11 |
| Audio converter | 5 | 3 | X-3 to X-6, X-8, X-9, X-11, X-12 |
| Image and scan converter | 4 | 4 | X-3 to X-6, X-8, X-9, X-11, X-12 |
| Entity extraction | 9 | 3 | X-1, X-7, X-12 |
| Writers | 13 | 3 | X-3 to X-8, X-11 |
| Index | 7 | 3 | X-7, X-12 |
| Search | 5 | 2 | X-1, X-7 |
| Answer | 6 | 3 | X-1, X-12 |
| Verify | 5 | 2 | X-1 |
| CLI (D33) | 6 | 3 | ENG-1 |
| Engine and local API (D26) | 5 | 1 | — |
| Cross-cutting | 13 | 5 | — |

---

## 0. Internal contradictions and tensions in SPEC.md

Each one is resolved by the gap(s) named in brackets.

1. **D8 vs D9.** Wikilinks are "written into companion files" (D9), but Markdown and text notes have no companion (Ingestion table: "Indexed as-is") and may not be edited (D8). It is undefined where plain notes' links go. [WRT-5]
2. **D24 contradicts itself and D19/D20.** "Generated wikilinks only target files that carry the app's YAML header", yet "user notes are reached through a link on the generated page" (D24), entity pages link to the user's own note (D20), and every Mention line is "sourced" (D19), often from a plain user note. [WRT-3, WRT-4]
3. **D15 and the Ingestion section vs D25.** "Every [generated file] carries … a do-not-edit warning", but _aliases.md is the one generated file the user may edit. [WRT-11]
4. **D15 vs the Scan contract.** The manifest records only files the app creates, yet Scan's input is "Notes folder, manifest" and its output lists new, changed and deleted *user* files. Detecting those needs a record of source hashes that SPEC.md does not define. [SCAN-2]
5. **D41 vs the ask pipeline.** "Models load one at a time … follow-up questions skip reloading", but every question needs the embedding model (query vector), the reranker and the answer model. Strictly one at a time means three loads per question. A one-shot CLI `ask` also unloads everything on exit. [CAT-13, CLI-3]
6. **D34 vs D29 (verified).** D34 avoids PyTorch. But txtai's standard install has `torch>=2.4` and `transformers` as required dependencies; only a separately built `txtai_minimal` package omits them ([txtai setup.py](https://raw.githubusercontent.com/neuml/txtai/master/setup.py)). [IDX-7]
7. **Python floor vs txtai (verified).** pyproject says `>=3.9`, but current txtai declares `python_requires=">=3.11"` ([txtai setup.py](https://raw.githubusercontent.com/neuml/txtai/master/setup.py)). [X-2]
8. **D6 vs model acquisition.** "No account, key or connection needed", but model files must reach the machine somehow. [CAT-9]
9. **Sequence step 5 vs D15.** Entity pages "get new Mention lines appended" (append-only), but stale and orphaned generated content must be cleaned up when a note changes or is deleted. [WRT-12]
10. **D38/D40 vs D48.** Answers have "a one-sentence answer, then detail" and may "offer the closest related note", but the Answer fields (summary, claims, status) have neither a detail field nor a closest-note field. [ANS-3, ANS-4]
11. **Draft vs final Answer.** Answer produces a "draft Answer" while D48's status enum is only verified, partial or not found. A draft's status is undefined. [ANS-2]
12. **Image and scan converter contract vs D38.** The contract lists no page markers, yet citations must point to "the exact … PDF page", including for scanned PDFs. [IMG-3]
13. **Writers contract vs model work.** Writers are "Rust where it speeds things up" with input "Extraction output, manifest", yet folder summaries (D7) and regenerated status lines (D19) need a language model. No module owns that model call. [ENT-6, WRT-7]
14. **D11 header for multi-source files.** "Source hash" is defined for companions (one source). Its meaning for entity pages, folder summaries and _aliases.md is undefined. [X-3]
15. **D23 implies entity pages are spread across directories** ("aliases of the entities in it"), but no rule places an entity page. [WRT-1, ENT-5]
16. **D13 vs D37 (wording only).** D13 says the answer model extracts entities; D37 allows a smaller one. D37 is later and presumably wins. [CAT-11]
17. **D41 rationale vs D5 (wording only).** "Largest models fit in 4 GB of VRAM" vs the answer model "may use 4–6 GB". Presumably D41 refers to the reference machine. [CAT-5]
18. **D27 feasibility risk.** "Models run in-process through txtai's llama.cpp support": txtai's llama.cpp LLM path is text-only as far as this review can tell, and llama.cpp reranking/vision may need llama-cpp-python (or another binding) directly. This is not verified; it is a risk, not a proven contradiction. [IMG-1, SRCH-3]

---

## 1. Scan and manifest (Rust, D12, D15, D32)

**SCAN-1 · BLOCKING** — Where does the manifest live, and in what format?
- Proposed: `<notes_root>/.archivist/manifest.json`, versioned JSON (`{"version": 1, "files": {path: entry}}`). It travels with the notes, so orphan cleanup and D25's "aliases file edited" detection survive a move to another machine (D22's rationale). Obsidian ignores dot-folders.
- Alternatives: (a) the app-data folder next to the index, keyed by vault; (b) a visible JSON file in the vault root.

**SCAN-2 · BLOCKING** — Since D15's manifest lists only generated files, what record does scan compare against to report new, changed and deleted *user* files (contradiction 4)?
- Proposed: a separate source-state record (path → hash, size, mtime) stored in app-data next to the index and committed only after a successful sync. This matches D22: on a new machine every source looks "new", but conversion is skipped wherever an existing companion's `source_hash` matches.
- Alternatives: (a) a `sources` section in the manifest (travels with the notes); (b) derive the state from the index contents.

**SCAN-3 · BLOCKING** — Which hash algorithm, and how is it written?
- Proposed: SHA-256 of the raw bytes, written as `sha256:<64 lowercase hex>`. Python's stdlib has it, so tests can compute expected values with no extra dependency; the prefix allows a later switch.
- Alternatives: (a) BLAKE3 (faster, fits D45; tests need the `blake3` package); (b) xxh3-128 (non-cryptographic, fastest).

**SCAN-4 · BLOCKING** — Is a file "changed" only when its content hash differs, or also when only its mtime or size differs?
- Proposed: the content hash decides. Size+mtime is only a shortcut to skip rehashing, so `touch` without an edit is *not* changed. Sync services rewrite mtimes, so mtime alone would cause needless reconversion.
- Alternatives: (a) any mtime or size change counts; (b) mtime only (fastest, least accurate).

**SCAN-5 · BLOCKING** — Which generated files does scan report as "orphaned"?
- Proposed: manifest entries whose recorded source no longer exists: a companion whose source file is gone, or a folder summary or _aliases.md whose folder is gone. Entity pages left with zero mentions are found by Writers (scan can't see mentions). This covers only what the filesystem alone can decide.
- Alternatives: (a) scan also parses entity pages to find zero-mention pages; (b) orphans are only companions.

**SCAN-6 · BLOCKING** — When is the staleness flag true?
- Proposed: when any list (new, changed, deleted, orphaned, missing) is non-empty, or no index exists yet. This is the simplest rule a test can check.
- Alternatives: (a) also when the chosen model for a task differs from a companion's `model` field (D11 "re-processing with better models"); (b) also when a generated file was edited by the user.

**SCAN-7 · BLOCKING** — Exactly which file extensions are sources, and is the match case-insensitive? (shared with all converters)
- Proposed (case-insensitive): text `.md .markdown .txt`; PDF `.pdf`; image `.png .jpg .jpeg .webp .tif .tiff .bmp .gif`; audio `.mp3 .m4a .wav .ogg .oga .opus .flac .aac`. Everything else is ignored silently. These are formats a standard ffmpeg/Pillow toolchain decodes.
- Alternatives: (a) add `.heic` (needs pillow-heif) and video containers (audio track only); (b) a user-configurable list.

**SCAN-8 · BLOCKING** — Which paths are skipped (hidden files and dirs, `.obsidian`, symlinks)?
- Proposed: skip every dot-prefixed file or directory (covers `.obsidian`, `.git`, `.trash`, `.archivist`); do not follow symlinks (to files or directories); skip generated files (see SCAN-9) as sources. D9 already treats symlinks as a hazard, and skipping avoids loops.
- Alternatives: (a) follow symlinks whose target stays inside the root; (b) also honour an `.archivistignore` file (gitignore syntax, via the `ignore` crate, MIT/Unlicense).

**SCAN-9 · BLOCKING** — Is a file treated as "generated" because it is in the manifest, because it carries the app's YAML marker (X-3), or both?
- Proposed: the manifest is authoritative. The YAML marker is the fallback when the manifest is missing or lost. Otherwise a companion like `session3.m4a.md` would be indexed and extracted as a user note.
- Alternatives: (a) manifest only; (b) marker only (no manifest needed for recognition).

**SCAN-10 · BLOCKING** — When a generated file other than _aliases.md no longer matches its manifest hash (the user edited it), how is it reported, and does sync overwrite it?
- Proposed: report it in an `edited` list; sync leaves it untouched and warns. Losing a user's typing is worse than one stale page. D15 permits overwriting, so this needs the owner's call.
- Alternatives: (a) overwrite on next sync (D15 literal); (b) treat it like _aliases.md, with the user's version authoritative.

**SCAN-11 · BLOCKING** — When a manifest-listed file was deleted by the user, does the app recreate it or respect the deletion?
- Proposed: report it in a `missing` list and recreate it on the next sync. The app owns these files, and the folder stays consistent.
- Alternatives: (a) respect the deletion, drop it from the manifest and never regenerate it until its source changes; (b) recreate only companions.

**SCAN-12 · MINOR** — Path format in results. Proposed: vault-relative, `/` separators, Unicode NFC, sorted ascending (see X-7). Alternative: absolute `Path` objects.

**SCAN-13 · MINOR** — Renames and moves. Proposed: reported as deleted + new. Alternative: detect by hash and report `moved`, so a companion can be renamed instead of an hour of audio being re-transcribed (worth considering given D2).

**SCAN-14 · MINOR** — D32 lists "watching" as a Rust job, but D12 makes sync user-initiated. Is a file watcher in v1? Proposed: no watcher in v1; scan runs at launch. Alternative: the engine (D26) watches and updates the staleness flag live.

**SCAN-15 · MINOR** — Unreadable files or files changing mid-scan. Proposed: list them in `errors` with a message and continue. Alternative: abort the scan.

**SCAN-16 · MINOR** — Expose PyO3 classes directly or wrap them in Python typed objects? Proposed: a thin Python wrapper returning the same typed-object kind as every other module (X-1). Alternative: `#[pyclass]` objects with getters.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/scan.py  (thin wrapper over archivist._core)
ManifestKind = Literal["companion", "entity", "folder_summary", "aliases"]

class ManifestEntry:          # typed object (X-1)
    path: str                 # vault-relative, "/" separators
    kind: ManifestKind
    hash: str                 # "sha256:<hex>" of the bytes last written
    sources: tuple[str, ...]  # vault-relative sources; () when not applicable

class ScanResult:
    new: tuple[str, ...]        # user source files, sorted
    changed: tuple[str, ...]
    deleted: tuple[str, ...]
    orphaned: tuple[str, ...]   # generated files whose source/folder is gone
    edited: tuple[str, ...]     # generated files whose hash != manifest (SCAN-10)
    missing: tuple[str, ...]    # manifest files absent on disk (SCAN-11)
    errors: tuple[ScanError, ...]
    stale: bool

class ScanError:
    path: str
    message: str

def hash_file(path: os.PathLike) -> str: ...                     # "sha256:<hex>"
def scan(root: os.PathLike, *, manifest_path: os.PathLike | None = None,
         source_state_path: os.PathLike | None = None) -> ScanResult: ...

class Manifest:
    @classmethod
    def load(cls, path: os.PathLike) -> "Manifest": ...     # missing file -> empty
    def save(self) -> None: ...                              # atomic write
    def get(self, path: str) -> ManifestEntry | None: ...
    def record(self, entry: ManifestEntry) -> None: ...
    def remove(self, path: str) -> None: ...
    def entries(self) -> tuple[ManifestEntry, ...]: ...
```

---

## 2. Model catalog and hardware probe (Python + catalog, D5, D16, D36, D37, D41)

**CAT-1 · BLOCKING** — In what file format, at what location and with which field names is the model catalog (D16) stored?
- Proposed: `archivist/catalog.json`, shipped in the package. JSON needs no parser dependency on any Python version (tomllib is 3.11+). Fields are listed in the interface below.
- Alternatives: (a) TOML (needs `tomli` below 3.11); (b) a Python module constant.

**CAT-2 · BLOCKING** — What is the fixed list of task names?
- Proposed: `speech`, `vision`, `embedding`, `reranker`, `answer`, `extraction`. `extraction` may resolve to the same entry as `answer` (D37).
- Alternatives: (a) drop `extraction` and always use `answer` (D13 literal); (b) add a separate `verify` task (D17).

**CAT-3 · BLOCKING** — Which concrete models are catalog entries for each task (D18: each choice is confirmed by the owner)?
- Proposed: the owner approves a short ladder per task, for example whisper.cpp tiny → large-v3-turbo; one or two GGUF VLMs with an mmproj file; one small GGUF embedding model and one GGUF reranker; two or three instruct models at Q4 for answer. Each needs a licence check (D31). The probe can't be implemented or tested for real without the list. Tests can use a fixture catalog.
- Alternatives: (a) start with exactly one model per task and grow; (b) the lead researches candidates and the owner picks.

**CAT-4 · BLOCKING** — How is "fits fully in GPU memory" computed?
- Proposed: the catalog's measured `vram_bytes` (weights + KV cache at the configured context + compute buffers) must be ≤ total VRAM − headroom, with headroom = max(512 MiB, 10 %) for the display and compositor. A test can check this exactly from a fake `HardwareInfo`.
- Alternatives: (a) compare against *free* VRAM at probe time (varies run to run); (b) GGUF file size × 1.2.

**CAT-5 · BLOCKING** — Do D5's caps refer to file size or runtime footprint? Is 6 GB a hard cap for the answer model, and is "4" in "4–6 GB" a floor?
- Proposed: runtime footprint (`vram_bytes`): ≤ 2 GiB for every non-answer task, ≤ 6 GiB for answer, no floor. The reference machine runs a ~3–3.5 GB answer model (Answer generation section).
- Alternatives: (a) file size; (b) no cap for answer beyond "fits".

**CAT-6 · BLOCKING** — Among models that fit, which is chosen (D36: accuracy first, then speed; D5: larger answer models only where that "measurably improves answers")?
- Proposed: the fitting entry with the best owner-maintained `quality_rank`, with ties broken by the smaller `vram_bytes`. This keeps "measurably better" an owner-recorded fact, not a runtime guess.
- Alternatives: (a) always the largest that fits; (b) a separate `speed_rank` used within an accuracy band.

**CAT-7 · BLOCKING** — What happens with no GPU, or with a non-NVIDIA GPU (D5, D36)?
- Proposed: NVIDIA → CUDA; AMD or Intel → llama.cpp/whisper.cpp Vulkan backend when available; Apple Silicon → Metal with budget = 60 % of unified RAM. With no usable GPU → CPU, with the minimum viable model per task and a printed warning. D5 says "no fixed minimum spec", so the app must still run.
- Alternatives: (a) on CPU, pick the best model fitting in system RAM minus 2 GB (slow but accurate); (b) refuse to run without a supported GPU.

**CAT-8 · BLOCKING** — How is hardware detected, and what fields does `HardwareInfo` have?
- Proposed: NVIDIA VRAM via `nvidia-ml-py` (BSD-3); RAM and CPU via `psutil` (BSD-3). Selection is a pure function `choose_models(hardware, catalog)`, so tests pass fake hardware without needing a GPU.
- Alternatives: (a) parse `nvidia-smi` output; (b) ask ggml/llama.cpp for device memory.

**CAT-9 · BLOCKING** — How do model files get onto the machine, given D6 "no connection needed" (contradiction 8)?
- Proposed: on first run, after explicit user confirmation, download the chosen files from Hugging Face into `<app-data>/models/` and verify a catalog `sha256`. The app is fully offline afterwards; `ARCHIVIST_MODELS_DIR` overrides the location. This reads D6 as covering everyday use.
- Alternatives: (a) the app prints a download list and the user fetches files manually; (b) models are bundled with an installer.

**CAT-10 · BLOCKING** — Where is the first-run choice stored, and when is the hardware re-probed?
- Proposed: `<app-data>/config.json` holds the chosen model id per task plus a hardware fingerprint (GPU name, VRAM, RAM). Re-probe when the fingerprint changes or on `archivist probe --force`.
- Alternatives: (a) probe at every launch; (b) probe only on explicit command.

**CAT-11 · BLOCKING** — How does the probe know a smaller model "extracts as accurately" as the answer model (D37)?
- Proposed: a catalog flag `extraction_ok: true`, set by the owner after an offline evaluation on the test books. If no fitting entry has it, extraction uses the answer model.
- Alternatives: (a) a built-in mini-benchmark at first run; (b) always use the answer model for now.

**CAT-12 · BLOCKING** — What makes an answer model "capable enough" to check that passages support the answer (D17)?
- Proposed: a catalog flag `can_verify: bool` per answer entry, set by the owner after evaluation. The probe reports `verify_with_model`.
- Alternatives: (a) a parameter-count threshold (e.g. ≥ 7B); (b) always run the check.

**CAT-13 · BLOCKING** — May the embedding and reranker models stay resident alongside the answer model at ask time, and on which device (contradiction 5)?
- Proposed: D41's "one at a time" applies to the large models (speech, vision, extraction, answer). The small embedding and reranker models stay resident on CPU, or on GPU when the remaining VRAM fits, so follow-up questions skip reloading.
- Alternatives: (a) strict one-at-a-time (three loads per question); (b) load all three on GPU when their sum fits, otherwise swap.

**CAT-14 · MINOR** — Context length used for LLM `vram_bytes`. Proposed: 8192 tokens for answer, 4096 for extraction. Alternative: per-entry value in the catalog.

**CAT-15 · MINOR** — Catalog `input_limit` units: tokens for llama.cpp models; for speech, the field is unused (whisper windows internally). Alternative: seconds for speech.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/catalog.py
Task = Literal["speech", "vision", "embedding", "reranker", "answer", "extraction"]
Backend = Literal["llama.cpp", "whisper.cpp"]

class CatalogEntry:
    id: str                    # e.g. "whisper-large-v3-turbo-q5_0"
    task: Task
    backend: Backend
    repo: str                  # Hugging Face repo id
    filename: str              # model file in repo
    mmproj: str | None         # vision projector file (vision only)
    sha256: str
    file_bytes: int
    vram_bytes: int            # measured runtime footprint at context_tokens
    context_tokens: int        # 0 when not applicable
    input_limit: int           # max input tokens the model handles safely (D16)
    quality_rank: int          # 1 = best, owner-maintained
    extraction_ok: bool        # D37
    can_verify: bool           # D17
    license: str

def load_catalog(path: os.PathLike | None = None) -> tuple[CatalogEntry, ...]: ...

# archivist/probe.py
class HardwareInfo:
    gpu_vendor: Literal["nvidia", "amd", "intel", "apple", "none"]
    gpu_name: str | None
    vram_total_bytes: int      # 0 when no GPU
    ram_total_bytes: int
    cpu_cores: int
    os: Literal["linux", "windows", "macos"]
    backends: tuple[str, ...]  # e.g. ("cuda", "vulkan", "cpu")

class ModelChoice:
    task: Task
    entry: CatalogEntry
    device: Literal["gpu", "cpu"]

class Selection:
    choices: tuple[ModelChoice, ...]   # exactly one per Task
    verify_with_model: bool            # D17
    def for_task(self, task: Task) -> ModelChoice: ...

def probe_hardware() -> HardwareInfo: ...
def choose_models(hardware: HardwareInfo, catalog: Sequence[CatalogEntry]) -> Selection: ...  # pure
def load_selection(config_path: os.PathLike | None = None) -> Selection | None: ...
def save_selection(selection: Selection, config_path: os.PathLike | None = None) -> None: ...
```

---

## 3. PDF text converter (Python or Rust, D2, D10, D11, D44)

**PDF-1 · BLOCKING** — Which PDF text-extraction library? (SPEC: "library to be chosen"; D18)
- Proposed: `pypdfium2` (Apache-2.0 / BSD-3). It is fast, and it also renders pages for the scanned-PDF path (IMG-4), so one dependency serves both.
- Alternatives: (a) PyMuPDF (AGPL-3.0, compatible with D31; best layout fidelity); (b) pdfminer.six (MIT, pure Python, slow); (c) Rust `pdf-extract`/`lopdf` (D45).

**PDF-2 · BLOCKING** — What is the exact page-marker format?
- Proposed: a heading `## Page N` before each page's text, with N = 1-based physical page index. Headings are linkable in Obsidian (`[[doc.pdf.md#Page 3]]`), so citations get "the exact page" (D38) with one location mechanism.
- Alternatives: (a) an HTML comment `<!-- page 3 -->` (invisible, not linkable); (b) a bold line `**Page 3**` after `---`.

**PDF-3 · BLOCKING** — When does a PDF count as "with a text layer", and is a mixed PDF split per page?
- Proposed: decide per page. A page yielding fewer than 20 non-whitespace characters goes to the vision model (once that converter exists). The result is one companion per PDF whose `model` field names both tools. Many real PDFs mix typed and scanned pages.
- Alternatives: (a) a whole-document decision (any text ⇒ text path); (b) scanned if more than half the pages lack text.

**PDF-4 · BLOCKING** — What goes in the YAML `model` field when no model is used?
- Proposed: library name and version, e.g. `pypdfium2 4.30.0`. A library upgrade can then trigger reprocessing exactly like a model upgrade (D11).
- Alternatives: (a) the constant `text-layer`; (b) omit the field for PDFs.

**PDF-5 · MINOR** — Text cleanup. Proposed: the library's text per page, LF line endings, trailing whitespace stripped, form feeds removed, no de-hyphenation. Alternative: de-hyphenate and re-flow wrapped lines into paragraphs (better chunks and quotes).

**PDF-6 · MINOR** — Physical page index vs printed page labels ("iv", "23"). Proposed: physical, 1-based. Alternative: page labels where present.

**PDF-7 · MINOR** — Empty pages. Proposed: keep the marker with an empty body, so page numbering stays checkable. Alternative: omit them.

**PDF-8 · MINOR** — Encrypted or corrupt PDFs. Proposed: no companion; raise `ConversionError` and record it per X-9. Alternative: write a companion holding only the header and an error note.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/convert/pdf.py
class ConversionResult:
    source: str            # vault-relative source path
    companion: str         # vault-relative companion path ("doc.pdf.md")
    source_hash: str       # "sha256:<hex>"
    model: str             # e.g. "pypdfium2 4.30.0"
    pages_without_text: tuple[int, ...]   # 1-based; routed to the VLM (PDF-3)

def has_text_layer(pdf: os.PathLike) -> tuple[bool, ...]: ...     # per page
def convert_pdf(source: os.PathLike, *, root: os.PathLike,
                manifest: Manifest) -> ConversionResult: ...       # writes <source>.md via X-11
```

---

## 4. Audio converter (Python, whisper.cpp, D10, D27, D34)

**AUD-1 · BLOCKING** — Which whisper.cpp binding?
- Proposed: `pywhispercpp` (MIT). It runs in-process and can be built with CUDA, matching D27/D34.
- Alternatives: (a) the whisper.cpp CLI binary via subprocess (simplest GPU build; not in-process); (b) other Python bindings.

**AUD-2 · BLOCKING** — How are non-WAV formats decoded (whisper.cpp wants 16 kHz mono PCM)?
- Proposed: `ffmpeg` on PATH as a required external tool (LGPL/GPL builds, compatible with AGPL). It decodes every format in SCAN-7.
- Alternatives: (a) PyAV (BSD, bundles FFmpeg libraries); (b) soundfile/libsndfile (no m4a/aac, so a shorter extension list).

**AUD-3 · BLOCKING** — What is the exact timestamp format and granularity?
- Proposed: one line per whisper segment, `[HH:MM:SS] text`. Hours are always present and zero-padded, and the time is the segment start, rounded down to the second. This is compact, greppable, and the citation format "session3.m4a @ 00:12:31" maps to it directly.
- Alternatives: (a) a `## HH:MM:SS` heading every ~30 s, grouping segments (linkable as a heading); (b) whisper style `[00:12:31.200 --> 00:12:35.900] text`.

**AUD-4 · BLOCKING** — What language is the transcript in?
- Proposed: auto-detect and transcribe in the spoken language (no translation), recording `language: <code>` in the header.
- Alternatives: (a) a configured language; (b) always translate to English.

**AUD-5 · BLOCKING** — What accuracy must the chosen speech model reach on the D42 audio books for the test to pass?
- Proposed: word error rate ≤ 15 % against the book text after normalisation (lowercase, punctuation stripped, numbers as written), on the reference machine. This gives a fixed pass/fail line; tune it later.
- Alternatives: (a) relative only: no regression vs the previously accepted model (Testing section: "accuracy holds or improves"); (b) a stricter ≤ 10 %.

**AUD-6 · MINOR** — Silent, empty or very short audio. Proposed: header + empty body. Alternative: no companion and a recorded error.

**AUD-7 · MINOR** — Very long recordings. Proposed: rely on whisper.cpp's internal windowing; no app-level splitting. Alternative: split at silences.

**AUD-8 · MINOR** — Recording date from audio metadata, kept for fact dating (ENT-3). Proposed: store `recorded: YYYY-MM-DD` in the header when the container has a creation date. Alternative: ignore it.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/convert/audio.py
class TranscriptSegment:
    start_s: float
    end_s: float
    text: str

def transcribe(source: os.PathLike, *, model: ModelHandle) -> tuple[TranscriptSegment, ...]: ...
def convert_audio(source: os.PathLike, *, root: os.PathLike, manifest: Manifest,
                  model: ModelHandle | None = None) -> ConversionResult: ...   # None -> load the selected speech model
```

---

## 5. Image and scan converter (Python, llama.cpp VLM, D10, D46)

**IMG-1 · BLOCKING** — Which binding runs the vision-language model? (D27 says "through txtai's llama.cpp support", which may not accept images.)
- Proposed: `llama-cpp-python` (MIT) directly, with its multimodal chat handler and the model's mmproj file. This route is known to work for GGUF VLMs.
- Alternatives: (a) llama.cpp's multimodal CLI via subprocess; (b) only txtai's pipeline (feasibility unverified).

**IMG-2 · BLOCKING** — What does an image companion contain, especially for an image with no text (a photo or a map)?
- Proposed: a verbatim transcription of all visible text as Markdown (headings and lists kept). If there is no text, a `## Description` section with one short paragraph. Maps and photos are common in notes and would otherwise be unsearchable.
- Alternatives: (a) transcription only (empty body if there is no text); (b) always both transcription and description.

**IMG-3 · BLOCKING** — Do scanned-PDF companions carry page markers (contradiction 12)?
- Proposed: yes, the same `## Page N` markers as PDF-2. Page citations (D38) then work the same way for both PDF kinds.
- Alternatives: (a) one companion per page (`doc.pdf.p3.md`); (b) no markers, so scanned PDFs are cited at file level only.

**IMG-4 · BLOCKING** — Which library and resolution rasterise scanned PDF pages?
- Proposed: pypdfium2 at 200 DPI, with the long side capped at the VLM's maximum image size. It reuses the PDF-1 dependency.
- Alternatives: (a) 300 DPI (slower, better for small handwriting); (b) pdf2image + poppler (GPL, heavier install).

**IMG-5 · MINOR** — HEIC support (needs `pillow-heif`) and EXIF orientation. Proposed: apply EXIF rotation; HEIC only if the owner adds it to SCAN-7.

**IMG-6 · MINOR** — Who owns the transcription prompt text? Proposed: the implementer drafts it and the owner reviews it (prompts change accuracy).

**IMG-7 · MINOR** — Acceptance while D46 skips scan and handwriting tests. Proposed: test only file structure (header, page markers, non-empty body on a typed-text image).

**IMG-8 · MINOR** — Mixed PDFs (PDF-3): the image converter fills only the textless pages inside the PDF companion. Proposed: yes, one companion per PDF.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/convert/image.py
def transcribe_image(image: os.PathLike | bytes, *, model: ModelHandle) -> str: ...
def convert_image(source: os.PathLike, *, root: os.PathLike, manifest: Manifest,
                  model: ModelHandle | None = None) -> ConversionResult: ...
def convert_scanned_pdf(source: os.PathLike, *, root: os.PathLike, manifest: Manifest,
                        pages: Sequence[int] | None = None,          # None = all pages
                        model: ModelHandle | None = None) -> ConversionResult: ...
```

---

## 6. Entity extraction (Python, llama.cpp, D13, D19, D21, D37)

**ENT-1 · BLOCKING** — What are the exact typed objects and field names for "entities, aliases and dated facts with sources"?
- Proposed: see the interface below (`ExtractionResult`, `Entity`, `Fact`, `Citation`).
- Alternatives: (a) a flat list of facts each carrying `entity`; (b) entities only, with facts derived by Writers.

**ENT-2 · BLOCKING** — Is the set of entity types fixed?
- Proposed: open. The model returns a lowercase free-text type, and the prompt suggests person, place, organisation, item, event, quest, creature. SPEC's own list ends in "etc.", and personal notes vary.
- Alternatives: (a) a fixed enum; (b) no types.

**ENT-3 · BLOCKING** — Where does a fact's date come from (D19 "dated", "chronological")?
- Proposed, in order: the source note's frontmatter `date`/`created`; then an ISO date in the file name; then the source file's mtime (for companions, the *source's*, never the companion's). Shown as `YYYY-MM-DD`. Ties are ordered by natural-sort path, then position in the file.
- Alternatives: (a) no calendar dates: order purely by natural path order ("session 2 < session 10") and print the note name instead of a date; (b) dates the model finds in the text, including in-fiction calendars.

**ENT-4 · BLOCKING** — What is one "mention" (D19: "one dated, sourced line per mention")?
- Proposed: one line per distinct fact the model extracts from a note. A note that only names the entity gets one line, "mentioned", with its location.
- Alternatives: (a) exactly one line per (entity, note), summarising that note's facts; (b) one line per textual occurrence.

**ENT-5 · BLOCKING** — Are entities vault-wide or per directory, and how are names merged across notes?
- Proposed: vault-wide, keyed by case-folded NFC name. Merges come from extracted aliases plus _aliases.md files (user-edited files authoritative, D25). Homonyms (two different "Grimble"s) are not separated in v1.
- Alternatives: (a) scoped per top-level folder (e.g. per campaign); (b) model-assisted disambiguation.

**ENT-6 · BLOCKING** — Which module and model write the entity status line (D19, "regenerated where facts changed")?
- Proposed: extraction exposes `summarise_entity(...)`, run in the extraction batch (D41) for entities whose facts changed. Writers only format. This keeps all model calls in model modules.
- Alternatives: (a) Writers call the model; (b) no model: the status line is the most recent fact verbatim.

**ENT-7 · BLOCKING** — Which files are extraction inputs?
- Proposed: user text notes and companions. Never entity pages, folder summaries or _aliases.md, which would create feedback loops.
- Alternatives: (a) also folder summaries; (b) user notes only (companions excluded).

**ENT-8 · BLOCKING** — How is a fact's source location (heading, page or timestamp) determined?
- Proposed: the model returns a verbatim quote; code finds it in the text (same normalisation as VER-1) and derives the location from its position. Facts whose quote isn't found are dropped, the same strictness as D38.
- Alternatives: (a) the model returns the location directly; (b) location = the chunk the text came from.

**ENT-9 · BLOCKING** — How are tests made deterministic for a model-based module, and what recall must the real model reach?
- Proposed: the function takes an injectable model handle, so parsing, merging and location logic are tested with a fake. Real-model tests use temperature 0, a fixed seed, and require recall ≥ 80 % of a hand-labelled entity list from the test books.
- Alternatives: (a) real-model tests only; (b) relative acceptance only (no regression).

**ENT-10 · MINOR** — Notes longer than the extraction context. Proposed: split by headings into windows and merge results. Alternative: truncate.

**ENT-11 · MINOR** — Output format. Proposed: JSON constrained by a llama.cpp grammar/JSON schema. Alternative: free text plus a parser.

**ENT-12 · MINOR** — Language. Proposed: entity names as written in the note. Alternative: normalise to English.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/types.py (shared)
class Location:
    kind: Literal["heading", "page", "timestamp", "none"]
    value: str        # heading text ("Loot"), page ("3"), timestamp ("00:12:31"), "" for none

class Citation:
    file: str         # vault-relative path of the text actually read (note or companion)
    location: Location

# archivist/extract.py
class Fact:
    text: str                 # one-sentence fact
    quote: str                # verbatim supporting text from the source
    date: str | None          # "YYYY-MM-DD" (ENT-3)
    source: Citation

class Entity:
    name: str                 # canonical display name
    type: str                 # ENT-2
    aliases: tuple[str, ...]
    facts: tuple[Fact, ...]

class ExtractionResult:
    file: str
    entities: tuple[Entity, ...]

def extract_entities(text: str, *, file: str, note_date: str | None,
                     model: ModelHandle | None = None) -> ExtractionResult: ...
def summarise_entity(name: str, facts: Sequence[Fact], *,
                     model: ModelHandle | None = None) -> str: ...        # ENT-6
def summarise_folder(folder: str, texts: Sequence[str], child_summaries: Sequence[str], *,
                     model: ModelHandle | None = None) -> str: ...        # WRT-7 proposal
```

---

## 7. Writers (Rust where faster, D7, D9, D14, D15, D19–D25, D30)

**WRT-1 · BLOCKING** — Which directory does an entity page `_Name.md` live in (D23 implies pages sit in several directories)?
- Proposed: the lowest common ancestor folder of all notes that mention the entity. Single-folder campaigns keep their entities local; widely used entities rise toward the root. The page moves (delete + create) when its mention set widens.
- Alternatives: (a) the folder of the earliest mention (stable, may look arbitrary); (b) always the vault root (then there is effectively one _aliases.md, against D23's "each directory").

**WRT-2 · BLOCKING** — What is the exact layout of an entity page?
- Proposed:
  ```markdown
  ---
  <header per X-3, kind: entity>
  aliases: [Grim, The Goblin King]
  ---
  <!-- do-not-edit warning per X-5 -->
  # Grimble

  **Status:** <one-sentence status line>

  Your note: [[Characters/Grimble]]

  ## Mentions

  - 2024-03-05 — Grimble gives the party the xyz quest. — [[Sessions/session3|session3 › Tavern]]
  ```
  This puts D19, D20 and D21 in fixed, testable places.
- Alternatives: (a) the status line in frontmatter (`status:`); (b) mentions as a Markdown table.

**WRT-3 · BLOCKING** — In what form do generated pages link to *user* notes (Mention sources, D20 "your note"), given D24's first clause (contradiction 2)?
- Proposed: read D24 as "generated links *to entities* target only generated pages", so generated pages may wikilink to user notes: `[[<vault-relative path without .md>#<heading>|<stem> › <heading>]]`. Companion sources link to the companion: `[[Sessions/session3.m4a#…]]`.
- Alternatives: (a) plain Markdown links `[session3](Sessions/session3.md#tavern)` (not wikilinks, so D24 holds literally); (b) Mention sources link only to companions or entity pages, with user notes named in plain text.

**WRT-4 · BLOCKING** — Which user note is "the user's own note for that entity" (D20)?
- Proposed: any user note in the vault whose file stem equals the entity name or one of its aliases (case-folded, NFC). If there are several, link all, sorted by path.
- Alternatives: (a) the same folder as the entity page only; (b) also notes whose own frontmatter `aliases` contain the name.

**WRT-5 · BLOCKING** — Where do D9's wikilinks go in companions, and what about plain Markdown notes that have no companion (contradiction 1)?
- Proposed: append an `## Entities` section at the end of each companion with one `[[_Grimble|Grimble]]` per line, sorted. Plain notes get no outgoing links (D8) and are connected only through entity pages' Mention lines. Inline links would change the companion text that quotes are verified against (D38).
- Alternatives: (a) a link-only companion for every Markdown note (`note.md.md`), making D9 uniform but doubling the file count; (b) inline links on the first mention in companion text.

**WRT-6 · BLOCKING** — How are wikilinks to entity pages written when the file name is not unique in the vault?
- Proposed: the bare name `[[_Grimble|Grimble]]` when unique in the vault, otherwise the vault-relative path `[[Campaign A/_Grimble|Grimble]]`. This is Obsidian's own "shortest path" rule, and D24's example is the unique case.
- Alternatives: (a) always the vault-relative path; (b) always the bare name.

**WRT-7 · BLOCKING** — What generates folder summaries (D7), and what is their layout, including the "folder-summary line" the chunker uses as a prefix?
- Proposed: a model call (`summarise_folder`, ENT section) writes 1–3 sentences from the folder's notes' openings and its child summaries. The first body line after the H1 is the one-sentence summary used as the prefix. It is followed by `## Contents`, listing links to the folder's companions, entity pages and subfolder summaries.
- Alternatives: (a) no model: a mechanical list of files, headings and entities; (b) a summary only, without a contents list.

**WRT-8 · BLOCKING** — What happens with folder-summary name edge cases?
- Proposed:
  - The root summary is named after the root directory.
  - A file the app already wrote (in the manifest) does not count as "taken".
  - If both `foldername.md` and `_foldername.md` are user files, write no summary and warn.
  - If the fallback `_X.md` collides with an entity page `_X.md` in the same folder, the folder summary becomes `_X (folder).md`.
  - If a user later creates `foldername.md` while the app owns `_foldername.md`, nothing changes.
- Alternatives: (a) on collision the entity page gets the suffix; (b) folder summaries always use `_foldername.md`.

**WRT-9 · BLOCKING** — What is the exact format of `_aliases.md`, and how does a user express merge and un-merge (D23, D25)?
- Proposed:
  ```markdown
  ---
  <header per X-3, kind: aliases>
  ---
  <!-- You may edit this file. One entity per line: "- Name: alias, alias".
       Move an alias to another line to re-assign it; delete an alias to undo a merge. -->
  # Aliases

  - Grimble: Grim, The Goblin King
  - Old Mill: The Mill
  ```
  It is plain to edit in any tool and trivially parsed.
- Alternatives: (a) a YAML mapping inside a code block; (b) a Markdown table.

**WRT-10 · BLOCKING** — After the user edits `_aliases.md` (so the app never overwrites it), what happens to entities discovered later in that directory?
- Proposed: the file is never written again. New entities' aliases live only in their entity pages, and `archivist status` lists "N entities not in your _aliases.md". This is the strictest reading of D25.
- Alternatives: (a) append new lines at the end (it does not overwrite the user's lines); (b) write a sibling proposal file the user can merge by hand.

**WRT-11 · BLOCKING** — Does `_aliases.md` carry the do-not-edit warning (contradiction 3)?
- Proposed: no. It carries the "you may edit" comment above instead, and keeps the YAML header so it is still recognised as generated.
- Alternatives: (a) the same warning as other files (contradicts D25 in practice); (b) no comment at all.

**WRT-12 · BLOCKING** — When a note is changed or deleted, are its old Mention lines removed (Sequence step 5 says "appended"; contradiction 9)?
- Proposed: Writers rebuild each affected entity page from the full current fact set, kept in an app-data fact store next to the index. Mentions from deleted or changed notes disappear; an entity with zero mentions has its page deleted as an orphan. Entity pages then always match the notes.
- Alternatives: (a) append-only, with stale lines struck through; (b) parse the existing page's Mention lines as the fact store (no extra store, more fragile).

**WRT-13 · BLOCKING** — How are entity names turned into file names?
- Proposed: replace `\ / : * ? " < > | # ^ [ ]` with `-`, collapse spaces, trim leading and trailing dots and spaces, NFC-normalise, and cap at 100 characters. Names that differ only in case on a case-insensitive filesystem merge into one entity. This covers Windows, macOS and Obsidian link syntax.
- Alternatives: (a) slugify to ASCII (`_grimble-the-great.md`, loses readability); (b) keep the name and refuse names containing illegal characters.

**WRT-14 · MINOR** — Mention order. Proposed: oldest first, matching "chronological" and putting the latest state at the bottom. Alternative: newest first.

**WRT-15 · MINOR** — Rewriting with unchanged content. Proposed: skip the write (no date bump), so sync services stay quiet. Alternative: always rewrite.

**WRT-16 · MINOR** — Rust vs Python split. Proposed: Python first; move to Rust if profiling shows writing is a bottleneck (D45). Alternative: Rust from the start.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/writers.py
class EntityRecord:                  # merged view across the vault
    name: str
    type: str
    aliases: tuple[str, ...]
    status: str                      # from summarise_entity (ENT-6)
    facts: tuple[Fact, ...]          # all current facts, any order (writer sorts)

class WriteReport:
    created: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    skipped: tuple[SkippedFile, ...]  # user-edited / name taken / aliases edited

class SkippedFile:
    path: str
    reason: Literal["user_edited", "name_taken", "aliases_user_owned"]

def write_entity_pages(root: os.PathLike, entities: Sequence[EntityRecord], *, manifest: Manifest) -> WriteReport: ...
def write_folder_summaries(root: os.PathLike, summaries: Mapping[str, str], *, manifest: Manifest) -> WriteReport: ...  # folder -> summary text
def write_aliases_files(root: os.PathLike, entities: Sequence[EntityRecord], *, manifest: Manifest) -> WriteReport: ...
def read_aliases_files(root: os.PathLike, *, manifest: Manifest) -> Mapping[str, tuple[str, ...]]: ...  # canonical -> aliases
def link_companions(root: os.PathLike, links: Mapping[str, Sequence[str]], *, manifest: Manifest) -> WriteReport: ...  # companion -> entity names
def entity_filename(name: str) -> str: ...            # WRT-13, e.g. "_Grimble.md"
def folder_summary_name(root: os.PathLike, folder: str, *, manifest: Manifest) -> str | None: ...  # WRT-8
```

---

## 8. Index (Python, txtai, D16, D22, D29, D34)

**IDX-1 · BLOCKING** — Where exactly in app-data does the index live, how is it keyed per notes folder, and how do tests redirect it?
- Proposed: `platformdirs.user_data_dir("archivist")/indexes/<first 16 hex of sha256(absolute notes root)>/` (platformdirs is MIT). The constructor takes `data_dir`, and the env var `ARCHIVIST_DATA_DIR` overrides it, so tests never touch the real app-data folder.
- Alternatives: (a) one index shared by all vaults; (b) keyed by a vault id stored in `.archivist/`.

**IDX-2 · BLOCKING** — Which files are indexed?
- Proposed: user text notes, companions, entity pages and folder summaries, not `_aliases.md`. Frontmatter and the do-not-edit comment are stripped. Entity pages carry the cross-note facts D19 relies on.
- Alternatives: (a) exclude entity pages and reach them only via the graph; (b) index frontmatter too.

**IDX-3 · BLOCKING** — How is text chunked?
- Proposed: split on Markdown headings, page markers and timestamp lines, then pack to ≤ the chunk size with no overlap. Each chunk carries its `Location`. Chunks then map 1:1 to citable locations.
- Alternatives: (a) fixed size with overlap (txtai segmentation); (b) sentence-based packing.

**IDX-4 · BLOCKING** — How is "the largest the model handles safely, minus headroom" computed (D16)?
- Proposed: chunk tokens = catalog `input_limit` − 64 headroom tokens, counted with the embedding model's own tokenizer. An over-long prefix is truncated to fit the headroom.
- Alternatives: (a) headroom computed per chunk from the actual prefix; (b) a 10 % safety margin plus headroom.

**IDX-5 · BLOCKING** — What is the exact contextual-prefix format, and is it part of `Passage.text`?
- Proposed: `"{file} | {folder} | {folder summary line}\n"`, used only for embedding and keyword scoring. `Passage.text` is the raw chunk, so quotes verify against the real source text (D38).
- Alternatives: (a) the prefix is stored in the text; (b) a prefix without the folder-summary line.

**IDX-6 · BLOCKING** — Is the graph built from explicit wikilinks only, or also from txtai's automatic similarity graph?
- Proposed: explicit links only (companion → entity, entity → source notes). D19 says "follows links".
- Alternatives: (a) txtai's semantic graph plus wikilinks; (b) the semantic graph only.

**IDX-7 · BLOCKING** — Is torch/transformers acceptable as a transitive dependency of txtai, given D34 (contradiction 6)?
- Proposed: use the `txtai_minimal` build if it works with llama.cpp vectors; otherwise accept torch as an installed but unused dependency, with all inference on llama.cpp. This needs the owner's call because it changes install size by gigabytes.
- Alternatives: (a) accept the full txtai install; (b) drop txtai for a lighter store (e.g. sqlite-vec + a Rust keyword index), which would revise D29.

**IDX-8 · MINOR** — Update API. Proposed: `update(changed, deleted)` upserts and deletes by file. Changing the embedding model forces a full rebuild.

**IDX-9 · MINOR** — Keyword scoring. Proposed: txtai's BM25 defaults. Alternative: tuned BM25 parameters.

**IDX-10 · MINOR** — Index format versioning. Proposed: store an index format version and embedding model id; rebuild on mismatch.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/index.py
class Chunk:
    file: str
    location: Location
    text: str                # raw text, no prefix
    prefix: str              # IDX-5

class IndexStats:
    files: int
    chunks: int
    embedding_model: str

def chunk_size(entry: CatalogEntry, *, headroom_tokens: int = 64) -> int: ...
def chunk_file(root: os.PathLike, file: str, *, max_tokens: int, tokenizer: Callable[[str], int]) -> tuple[Chunk, ...]: ...

class Index:
    def __init__(self, notes_root: os.PathLike, *, data_dir: os.PathLike | None = None,
                 embedding: ModelHandle | None = None) -> None: ...
    def update(self, changed: Iterable[str], deleted: Iterable[str]) -> IndexStats: ...
    def rebuild(self) -> IndexStats: ...
    def stats(self) -> IndexStats: ...
```

---

## 9. Search (Python, txtai, D17, D19, D34, D48)

**SRCH-1 · BLOCKING** — What are Passage's exact field names and types (D48 "heading, page or timestamp")?
- Proposed: `Passage(file: str, location: Location, text: str, score: float)`, with `Location` as in ENT. One field matches D48's single "heading, page or timestamp" item and is type-safe.
- Alternatives: (a) three optional fields `heading: str|None, page: int|None, timestamp: str|None`, at most one set; (b) a single string (`"#Tavern"`, `"page 3"`, `"00:12:31"`).

**SRCH-2 · BLOCKING** — What does `score` mean, what is its range, and how is the list ordered?
- Proposed: the reranker relevance in [0, 1] (sigmoid of the logit). The list is sorted descending, with ties broken by file then location. It gives a comparable number across queries.
- Alternatives: (a) the fused hybrid score before rerank; (b) raw reranker logits.

**SRCH-3 · BLOCKING** — Does Search include graph expansion and reranking (the table says Search outputs Passages; the overview groups "Rerank & answer")?
- Proposed: yes. Search = hybrid → graph expansion → rerank → top-k, so Answer receives exactly the passages it may cite.
- Alternatives: (a) a separate Rerank module; (b) rerank inside Answer.

**SRCH-4 · BLOCKING** — When does the app decide "nothing found" (D38)? Is there a score threshold in Search?
- Proposed: no threshold in Search; it always returns its top-k (possibly empty only if the index is empty). "Not found" comes only from Answer and Verify (no verified claims). This is one place for the decision and keeps Search testable.
- Alternatives: (a) Search returns an empty list below a calibrated score; (b) Answer refuses below a threshold.

**SRCH-5 · BLOCKING** — What is "the closest related note" (D38, D40)?
- Proposed: the file of the highest-scoring Search passage. If that file is a companion, it is reported as its source file; it is never an entity page or folder summary. If there are no passages, None.
- Alternatives: (a) the nearest note by whole-note embedding; (b) the entity page or folder summary that is closest.

**SRCH-6 · MINOR** — k values and fusion. Proposed: hybrid top 20 using txtai's built-in hybrid weighting; graph expansion of 1 hop adding ≤ 10 passages; rerank to `top_k=8` (a parameter). Alternative: a token budget instead of k.

**SRCH-7 · MINOR** — Graph expansion seeds. Proposed: entity pages that appear in hybrid results, or whose name or alias appears in the question. Alternative: results only.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/types.py
class Passage:
    file: str             # vault-relative path of the indexed text (note or companion)
    location: Location
    text: str
    score: float          # SRCH-2

# archivist/search.py
def search(question: str, *, index: Index, top_k: int = 8,
           reranker: ModelHandle | None = None) -> list[Passage]: ...
def closest_note(passages: Sequence[Passage]) -> str | None: ...   # SRCH-5
```

---

## 10. Answer (Python, llama.cpp, D4, D38, D48)

**ANS-1 · BLOCKING** — What are Claim's exact fields, especially the type of `source`?
- Proposed: `Claim(text: str, quote: str, source: Citation)`, where `source` equals the cited Passage's `file` + `location`. It is self-contained and renders straight into a citation.
- Alternatives: (a) `source: int`, an index into the passages list (unambiguous when two passages share a location); (b) a full copy of the Passage.

**ANS-2 · BLOCKING** — What type and status does the draft answer have (D48 has only verified, partial and not found)?
- Proposed: a separate `DraftAnswer(summary, claims)` with no status; only Verify produces `Answer`. An unverified object can then never be mistaken for a final one.
- Alternatives: (a) `Answer` with an extra status `"unverified"`; (b) `Answer` with `status=None`.

**ANS-3 · BLOCKING** — Where does D38's "then detail" live, given D48 has no detail field?
- Proposed: the detail *is* the ordered claims, each one sentence with its own citation. Free-text detail would be unverifiable under strict sourcing.
- Alternatives: (a) add `detail: str`, verified sentence by sentence; (b) detail allowed but shown as unverified.

**ANS-4 · BLOCKING** — Which field carries the closest related note (D38, D40)?
- Proposed: `closest_note: str | None` on `Answer`, set when status is `not_found`.
- Alternatives: (a) also set on `partial`; (b) no field, with the note named inside `summary`.

**ANS-5 · BLOCKING** — With zero passages, does Answer call the model?
- Proposed: no. It returns `DraftAnswer(summary="", claims=())` and Verify turns that into `not_found`.
- Alternatives: (a) raise an error; (b) let the model say it doesn't know.

**ANS-6 · BLOCKING** — What output format must the model produce, and what happens when it is unparseable?
- Proposed: JSON constrained by a llama.cpp grammar, `{summary, claims: [{text, quote, passage: <index>}]}`, mapped to `Citation` in code. Unparseable output becomes a draft with zero claims, which goes down the retry path (D40).
- Alternatives: (a) free text with `[n]` markers plus a parser; (b) raise on parse failure.

**ANS-7 · MINOR** — Answer language. Proposed: the question's language. Alternative: always English.

**ANS-8 · MINOR** — Context budget. Proposed: passages are cut to fit the context minus the prompt and a 512-token output reserve. Alternative: fixed top-k only.

**ANS-9 · MINOR** — Enforcing "one sentence" in `summary`. Proposed: validate a single terminal punctuation mark; otherwise treat it as a parse failure. Alternative: no check.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/types.py
Status = Literal["verified", "partial", "not_found"]

class Claim:
    text: str
    quote: str
    source: Citation

class DraftAnswer:
    summary: str
    claims: tuple[Claim, ...]

class Answer:
    summary: str
    claims: tuple[Claim, ...]
    status: Status
    closest_note: str | None        # ANS-4

# archivist/answer.py
def draft_answer(question: str, passages: Sequence[Passage], *,
                 model: ModelHandle | None = None,
                 failed_claims: Sequence[Claim] = ()) -> DraftAnswer: ...   # failed_claims used on retry (VER-4)
```

---

## 11. Verify (Rust or Python, D17, D38, D40)

**VER-1 · BLOCKING** — How is a quote matched against a passage (normalisation, fuzziness, minimum length)?
- Proposed:
  - Normalise both sides: NFKC; casefold; curly quotes → straight; en and em dashes → `-`; strip Markdown emphasis characters `* _ \``; collapse all whitespace to one space.
  - The quote must then be an exact substring.
  - No ellipses, and at least 3 words.
  - An empty quote fails.

  This is strict, as D38 requires, but tolerant of formatting.
- Alternatives: (a) fuzzy matching (rapidfuzz `partial_ratio` ≥ 95, MIT); (b) exact byte match.

**VER-2 · BLOCKING** — What is a quote matched against: the cited passage only, or the whole source file? And what if several passages share the same file + location?
- Proposed: the concatenation of all given passages with that citation. A citation not among the passages fails. Long sections split into several chunks then don't fail spuriously, and no file I/O is needed.
- Alternatives: (a) the whole source text read from disk; (b) a single passage by index (requires ANS-1 alternative a).

**VER-3 · BLOCKING** — In a partial answer, what happens to the one-sentence summary, which may rest on dropped claims?
- Proposed: if every claim verifies, keep the summary. Otherwise the summary becomes the text of the first verified claim, so no unverified sentence reaches the user.
- Alternatives: (a) keep the summary unchanged and only mark the answer partial; (b) the summary must carry its own quote and is verified like a claim.

**VER-4 · BLOCKING** — What are the retry semantics (D40)?
- Proposed:
  - The ask orchestrator (ENG-5) owns the loop; Verify itself is pure.
  - If any claim fails, call Answer once more with the same passages and the failed claims as feedback, then verify again.
  - The final answer uses only the second attempt's verified claims.
  - No retry if the first draft fully verifies.
- Alternatives: (a) retry only when *all* claims fail; (b) keep the union of verified claims from both attempts; (c) the retry also re-runs Search with a larger k.

**VER-5 · BLOCKING** — When the model-based support check is on (D17, CAT-12), is it per claim or per answer, and what does a "not supported" result do?
- Proposed: per claim, a yes/no prompt to the already resident answer model (D41). "No" counts as a failed claim, exactly like a quote failure.
- Alternatives: (a) one whole-answer check, where failure makes the answer partial; (b) advisory only (logged, not enforced).

**VER-6 · MINOR** — Status mapping. Proposed: all claims verified → `verified`; some → `partial`; none, or zero claims → `not_found` with `closest_note` set. This is D40 restated; confirm.

**VER-7 · MINOR** — Language. Proposed: Python (unicodedata, simple string operations; not a hotspot). Alternative: Rust (D45) if profiling says so.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/verify.py
class ClaimCheck:
    claim: Claim
    quote_found: bool
    supported: bool | None      # None when the model check is off

def check_claims(draft: DraftAnswer, passages: Sequence[Passage], *,
                 checker: ModelHandle | None = None) -> tuple[ClaimCheck, ...]: ...
def verify(draft: DraftAnswer, passages: Sequence[Passage], *,
           checker: ModelHandle | None = None,
           closest_note: str | None = None) -> Answer: ...
def normalise_quote(text: str) -> str: ...     # VER-1, public so tests can pin it
```

---

## 12. CLI (D12, D33; Typer, `archivist.cli:app`)

**CLI-1 · BLOCKING** — What are the commands and arguments?
- Proposed: `archivist status [ROOT]`, `archivist sync [ROOT]`, `archivist ask [ROOT] QUESTION`, `archivist chat [ROOT]` (REPL), `archivist probe [--force]`. ROOT defaults to the last used root saved in config.
- Alternatives: (a) `archivist init ROOT` once, then commands take no ROOT; (b) ROOT always required.

**CLI-2 · BLOCKING** — Does the CLI call the engine in-process, or talk to the background engine's local API (D26)?
- Proposed: in-process for v1, through `archivist.engine`. The local API (ENG section) arrives with the Obsidian plugin. D33 says the CLI is "cheapest to build and easiest to test against".
- Alternatives: (a) the CLI is an API client from day one; (b) both, selected by a flag.

**CLI-3 · BLOCKING** — How do follow-up questions skip model reloading (D41) when `ask` is a one-shot process (contradiction 5)?
- Proposed: `archivist chat` is a REPL that keeps models resident. A one-shot `ask` reloads each time.
- Alternatives: (a) `ask` auto-starts the background engine, which keeps models resident; (b) accept reloading in v1.

**CLI-4 · BLOCKING** — What is the exact output format, including how citations are rendered?
- Proposed (text), plus `--json` printing the `Answer` object:
  ```
  <summary>

  - <claim text>
    "<quote>" — <file> › <heading> | <file>, p. 3 | <file> @ 00:12:31
  [partial: 2 unverified claims removed]
  [Not found. Closest related note: <path>]
  ```
  Citations name the source file (not the companion) with the D38 location.
- Alternatives: (a) Markdown with wikilinks for pasting into Obsidian; (b) text only.

**CLI-5 · BLOCKING** — What are the exit codes?
- Proposed: 0 for any answer status (not found is a valid answer); 1 for runtime errors; 2 for usage errors (Typer's default); `status` exits 0 when up to date and 3 when stale, so it is scriptable.
- Alternatives: (a) non-zero exit on not found; (b) `status` always 0.

**CLI-6 · BLOCKING** — How does the launch-time staleness notice (D12) appear?
- Proposed: every command except `probe` runs a scan first. When stale, it prints to stderr: `Index out of date: N new, M changed, K deleted. Run "archivist sync".` `ask` still answers from the current index.
- Alternatives: (a) `ask` refuses while stale; (b) only `status` reports staleness.

**CLI-7 · MINOR** — Confirmation prompts. Proposed: `sync` runs without confirmation (the user already asked for it); model downloads ask for confirmation unless `--yes`.

**CLI-8 · MINOR** — Progress display. Proposed: a progress bar per batch (audio, images, PDFs, extraction, index) on stderr; quiet with `--quiet`.

**CLI-9 · MINOR** — Sync summary. Proposed: counts of created, updated and deleted files plus the error list (X-9) at the end.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/cli.py  (Typer app; tests use typer.testing.CliRunner)
app = typer.Typer(help="Local notes assistant")

@app.command()  def status(root: Path | None = None) -> None: ...
@app.command()  def sync(root: Path | None = None, yes: bool = False, quiet: bool = False) -> None: ...
@app.command()  def ask(question: str, root: Path | None = None, json: bool = False) -> None: ...
@app.command()  def chat(root: Path | None = None) -> None: ...
@app.command()  def probe(force: bool = False) -> None: ...
```

---

## 13. Engine and local API (D26)

**ENG-1 · BLOCKING** — When the local API exists, which transport and protocol does it use?
- Proposed: HTTP + JSON on 127.0.0.1 with a random port. The port and a random bearer token are written to `<app-data>/engine.json` (user-only permissions), so other local users or web pages can't call it.
- Alternatives: (a) a Unix domain socket or Windows named pipe; (b) JSON-RPC over stdio, with the front-end spawning the engine.

**ENG-2 · BLOCKING** — What are the endpoints and their payloads?
- Proposed: `GET /status` → ScanResult; `POST /sync` → job id; `GET /jobs/{id}` → progress and WriteReport; `POST /ask {question}` → Answer; `GET /models` → Selection. All payloads are the X-1 typed objects as JSON.
- Alternatives: (a) streaming answers over WebSocket or SSE; (b) only `/ask` and `/sync`.

**ENG-3 · BLOCKING** — Who starts and stops the engine, and does it serve one vault or several?
- Proposed: started on demand by a front-end; one engine per user, serving one vault at a time; exits after 30 min idle, which frees VRAM.
- Alternatives: (a) an OS-managed service that never exits; (b) one engine per vault.

**ENG-4 · BLOCKING** — What happens when a question arrives during a sync?
- Proposed: only one sync runs at a time. `ask` is answered from the last committed index and waits for the GPU if a sync batch holds it (D41).
- Alternatives: (a) reject `ask` during sync; (b) pause the sync to answer.

**ENG-5 · BLOCKING** — Which module owns the sync sequence (Ingestion steps 1–8) and the ask loop (search → answer → verify → retry)?
- Proposed: `archivist.engine` with `sync(root) -> SyncReport` and `ask(question, root) -> Answer`, used by both the CLI and the API. Neither job appears in the module table, yet both need tests.
- Alternatives: (a) the CLI orchestrates; (b) separate `archivist.sync` and `archivist.ask` modules.

**ENG-6 · MINOR** — HTTP library. Proposed: FastAPI + uvicorn (MIT/BSD) when the API is built. Alternative: stdlib `http.server`, with no dependency.

### Proposed interface — PROPOSAL, not decided

```python
# archivist/engine.py
class SyncError:
    path: str
    stage: Literal["scan", "convert", "extract", "write", "index"]
    message: str

class SyncReport:
    scan: ScanResult
    written: WriteReport
    index: IndexStats
    errors: tuple[SyncError, ...]

class Engine:
    def __init__(self, root: os.PathLike, *, data_dir: os.PathLike | None = None,
                 selection: Selection | None = None) -> None: ...
    def status(self) -> ScanResult: ...
    def sync(self, *, progress: Callable[[str, int, int], None] | None = None) -> SyncReport: ...
    def ask(self, question: str) -> Answer: ...      # search -> draft -> verify -> retry once (VER-4)
    def close(self) -> None: ...                     # unload models
```

---

## 14. Cross-cutting

**X-1 · BLOCKING** — How are typed objects implemented so that "a missing or wrong field is an error" (D47)?
- Proposed: pydantic v2 `BaseModel` with `strict=True, frozen=True, extra="forbid"` (MIT). It validates types at runtime and serialises to JSON for the API.
- Alternatives: (a) frozen dataclasses with `__post_init__` type checks (no dependency, hand-written checks); (b) attrs with validators.

**X-2 · BLOCKING** — What is the minimum Python version? pyproject says `>=3.9`, the dev venv is 3.14, and current txtai requires `>=3.11` (contradiction 7).
- Proposed: `>=3.11`, as txtai requires; it also gives stdlib `tomllib` and `X | None` syntax.
- Alternatives: (a) pin an older txtai that supports 3.9 or 3.10; (b) `>=3.12`.

**X-3 · BLOCKING** — What are the exact YAML header field names and values (D11), including the marker that identifies app-owned files (D24) and the header of multi-source files (contradiction 14)?
- Proposed:
  ```yaml
  ---
  archivist: companion            # kind: companion | entity | folder-summary | aliases (marker, D24)
  source: session3.m4a            # companions only; relative to this file's folder
  source_hash: sha256:<hex>       # companions only
  model: whisper.cpp ggml-large-v3-turbo-q5_0
  generated: 2026-12-08T03:40:00Z
  ---
  ```
  Entity pages add `aliases:` (D21). Multi-source files omit `source` and `source_hash`, and their staleness comes from the manifest's `sources` (SCAN API). `_aliases.md` uses `model: none`. These field names are unlikely to collide with users' own Obsidian properties.
- Alternatives: (a) prefixed keys (`archivist_source_hash`, …); (b) multi-source files carry a `sources: {path: hash}` map.

**X-4 · BLOCKING** — In what format is "date produced" written, and is it bumped when the content didn't change?
- Proposed: ISO 8601 UTC with seconds (`YYYY-MM-DDTHH:MM:SSZ`), under the key `generated`, not bumped when nothing else changed (WRT-15). Black-box tests treat this field as "any valid timestamp".
- Alternatives: (a) local date `YYYY-MM-DD`; (b) local time with offset.

**X-5 · BLOCKING** — What is the exact do-not-edit warning text, and where is it placed?
- Proposed: the first line after the frontmatter: `<!-- Generated by archivist. Do not edit: this file is rewritten on sync. Edit your own notes or _aliases.md instead. -->`. An HTML comment is hidden in Obsidian's reading view and in most Markdown renderers (D1 portability).
- Alternatives: (a) an Obsidian comment `%% … %%` (shows as raw text in other tools); (b) a visible callout `> [!warning] Generated file …`.

**X-6 · BLOCKING** — What is the common body layout and encoding for generated files?
- Proposed: UTF-8 without BOM, LF endings, exactly one trailing newline. The body starts with `# <title>` (the source file name for companions, the entity name for entity pages, the folder name for summaries). Byte-exact file tests (D44) then become possible.
- Alternatives: (a) no H1 title; (b) platform-native line endings.

**X-7 · BLOCKING** — What path convention is used in typed objects, the manifest and links?
- Proposed: vault-relative, `/` separators, NFC, case preserved, and no leading `./`. Results are then identical across OSes and testable.
- Alternatives: (a) absolute paths; (b) OS-native separators.

**X-8 · BLOCKING** — What happens when a generated file's name is already taken by a user file (e.g. the user already has `session3.m4a.md` without the marker)?
- Proposed: don't write the file. Record a `name_taken` skip, so the source stays unconverted and is reported every sync. D8 outranks completeness.
- Alternatives: (a) write `session3.m4a (archivist).md`; (b) treat the user's file as the companion.

**X-9 · BLOCKING** — What is the error policy?
- Proposed:
  - A per-file failure (corrupt, unreadable, unsupported codec, model error) never stops a sync.
  - Failures are collected in `SyncReport.errors`; no partial file is written, and the file is retried on the next sync.
  - Library exceptions subclass `archivist.errors.ArchivistError` (`ConversionError`, `ModelLoadError`, `OutOfVramError`, `ManifestError`).
  - Typed-object validation errors always raise.
- Alternatives: (a) fail fast on the first error; (b) write placeholder companions for failures.

**X-10 · MINOR** — Atomic writes. Proposed: a temp file in the same directory, then rename. This creates a temporary new file, which D8 allows.

**X-11 · BLOCKING** — Who physically writes companion files and records manifest entries (converters, Writers, or a shared helper)?
- Proposed: a shared helper `archivist.generated.write_generated(root, path, kind, header, body, manifest)`, Rust-backed for hashing and the atomic write. It is used by converters and Writers alike, so manifest updates happen in one place.
- Alternatives: (a) converters return text and Writers write everything (the Writers contract would then include companions); (b) each module writes and records itself.

**X-12 · BLOCKING** — How do tests get model files, avoid network access, and skip model tests on machines without the reference GPU?
- Proposed: every model-using function accepts an optional `ModelHandle` (fakes in unit tests). `ARCHIVIST_MODELS_DIR` points to pre-downloaded files. Pytest markers `model` and `reference_gpu` skip when files or the GPU are absent. Tests never use the network.
- Alternatives: (a) tests download models on first run; (b) model tests run only in a manual job.

**X-13 · BLOCKING** — How does a test assert that the active model is "fully in GPU memory" (D36)?
- Proposed: `ModelHandle` exposes `fully_on_gpu: bool` (all layers offloaded, no CPU fallback) and `vram_bytes_used: int`, measured with NVML around the load.
- Alternatives: (a) an external nvidia-smi measurement only; (b) parse llama.cpp's load log.

**X-14 · BLOCKING** — Which operating systems must v1 support? This affects probe backends, case-insensitive filesystems and reserved file names.
- Proposed: Linux and Windows (the reference machine is an NVIDIA laptop; D9 mentions Windows), with macOS best-effort.
- Alternatives: (a) Linux only for v1; (b) all three from the start.

**X-15 · MINOR** — Non-UTF-8 text notes. Proposed: try UTF-8, fall back to `charset-normalizer` (MIT) detection. Alternative: skip with an error.

**X-16 · MINOR** — Hidden-test directory names. Proposed: `scan`, `catalog`, `pdf`, `audio`, `image`, `extraction`, `writers`, `index`, `search`, `answer`, `verify`, `cli`, `engine`, `integration`.

**X-17 · MINOR** — Logging. Proposed: stdlib `logging`, no telemetry and no network calls except the CAT-9 download.

**X-18 · MINOR** — Reor (D29, D31): which parts, if any, are reused? Proposed: none until a concrete gap in txtai is found; each reuse needs owner confirmation (D18).

### Proposed shared interface — PROPOSAL, not decided

```python
# archivist/models.py  (D41 one-at-a-time manager; X-12, X-13)
class ModelHandle(Protocol):
    entry: CatalogEntry
    fully_on_gpu: bool
    vram_bytes_used: int
    def complete(self, prompt: str, *, grammar: str | None = None,
                 max_tokens: int = 512, temperature: float = 0.0, seed: int = 0) -> str: ...

class ModelManager:
    def __init__(self, selection: Selection, *, models_dir: os.PathLike | None = None) -> None: ...
    def get(self, task: Task) -> ModelHandle: ...   # unloads the previous large model (D41, CAT-13)
    def unload_all(self) -> None: ...

# archivist/generated.py  (X-3 to X-6, X-11)
GeneratedKind = Literal["companion", "entity", "folder-summary", "aliases"]

class GeneratedHeader:
    kind: GeneratedKind
    model: str
    generated: str                 # ISO 8601 UTC
    source: str | None
    source_hash: str | None
    aliases: tuple[str, ...]       # entity pages only

def write_generated(root: os.PathLike, path: str, header: GeneratedHeader, body: str, *,
                    manifest: Manifest, sources: Sequence[str] = ()) -> Literal["created", "updated", "unchanged", "skipped"]: ...
def read_header(path: os.PathLike) -> GeneratedHeader | None: ...   # None = not app-owned
```
