# Progress

Updated by the lead agent after each module passes.

| Module | Status | Implementer | Attempts | Notes |
| --- | --- | --- | --- | --- |
| Project skeleton | passed; reviewed; committed | Claude subagent | 2 | 3/3 tests pass. Python pinned to 3.12 (D64), repo-local interpreter in .python/ (uv), PyO3 0.30.1 abi3-py312, LICENSE, single version source. Open: wheel includes `__pycache__`. |
| Scan and manifest | hidden tests pass 165/165; round 2 (P-27..P-33) in progress; review pending | Claude subagent | 1 | Contract docs/contracts/scan.md |
| Model catalog and probe | waiting for owner batch (Q-CAT) | | | GPU not visible inside agent sandbox (see Environment) |
| PDF text converter | hidden tests pass 78/78; review in progress | Claude subagent | 1 | Contract docs/contracts/pdf.md; P-18..P-23; Q-PDF-1/2 pending but cheap |
| Generated-file helper (shared, P-7) | in progress: tests + implementation | Claude subagent | 1 | Contract docs/contracts/generated.md; D58, D60 |
| Audio converter | waiting for owner batch (Q-AUD); benchmark needs GPU | | | D63 benchmark pywhispercpp vs faster-whisper |
| Image and scan converter | not started | | | D46, D67 benchmark |
| Entity extraction | not started | | | |
| Summarizer | not started | | | New module (D71) |
| Writers | not started | | | D58 corrections, D60 collisions, D68 note.md.md |
| Index | not started | | | D49 full txtai |
| Search | not started | | | |
| Answer | not started | | | |
| Verify | not started | | | |
| CLI | not started | | | |
| Integration tests | not started | | | after search, answer, verify |
| Evaluation set | not started | | | book candidates in docs/research/models.md |

Deferred (D66): a smaller model set for machines without a GPU. Not built now.

## Environment

- GPU: the owner's terminal shows the RTX 4070 Laptop (8188 MiB, driver 620.85.02). Inside the lead agent's sandbox `nvidia-smi` fails ("couldn't communicate with the NVIDIA driver") and `ls -l /dev/nvidia*` prints only `total 0` (no /dev/nvidia0 or /dev/nvidiactl device nodes visible). The sandbox hides the GPU devices; GPU work waits until the sandbox exposes /dev/nvidia*.
- The home directory is read-only to agents: Cargo, uv and temp dirs are redirected into the repo (target/cargo-home, .uv-cache, target/tmp, .python).

## Provisional decisions (lead; owner reviews in batches)

| P | Decision | Reason |
| --- | --- | --- |
| P-1 | Typed objects: pydantic `strict=True, frozen=True, extra="forbid"`; sequences are tuples (X-1) | D47: wrong or extra fields fail loudly |
| P-2 | `archivist/errors.py`: ArchivistError, ManifestError, StateError, ConversionError (X-9) | One exception family to catch |
| P-3 | Paths vault-relative, `/`, NFC, sorted, root = "" (X-7, SCAN-12) | Same results on every OS; testable |
| P-4 | Hash written `sha256:<64 hex>` (SCAN-3) | Prefix allows a later algorithm change |
| P-5 | Generated-file layout: YAML `archivist: <kind>`, `source`, `source_hash`, `model`, `generated`; D58 warning as an HTML comment on the first line after the frontmatter; `# <title>`; UTF-8, LF, one trailing newline (X-3, X-5, X-6) | Marker identifies app files; comment hidden in reading view |
| P-6 | `generated` is UTC ISO 8601 with seconds and `Z` (X-4) | Unambiguous |
| P-7 | One shared helper `archivist.generated` adds header, warning and title, writes atomically and records the manifest; converters return body + model only (X-11, X-10) | Manifest updated in one place |
| P-8 | Source extensions: `.md .markdown .txt .pdf .png .jpg .jpeg .webp .tif .tiff .bmp .gif .mp3 .m4a .wav .ogg .oga .opus .flac .aac`, case-insensitive (SCAN-7) | Formats standard decoders handle |
| P-9 | `.archivist/` is never scanned, even with include_hidden | App data isn't a note |
| P-10 | Generated files are recognised by manifest entry or by the `archivist:` frontmatter key (SCAN-9) | Survives a lost manifest |
| P-11 | Source-state record (size, mtime, hash per source) in app-data under `vaults/<sha256 of root path>/state.json`, written by `commit_state` after a successful sync (SCAN-2) | D15's manifest lists only generated files |
| P-12 | Equal size and mtime ⇒ unchanged without hashing (D56) | Cheap rescans |
| P-13 | Manifest entry checks, first match wins: orphaned (all sources gone) → missing → edited (SCAN-5) | Each file in one list |
| P-14 | Unreadable files go to `errors`; scan continues (SCAN-15) | One bad file doesn't stop sync |
| P-15 | `stale` also when `edited` is non-empty (SCAN-6) | D58: corrections must be recorded by a sync |
| P-16 | Corrupt manifest → ManifestError; corrupt state → StateError; bad root → ArchivistError | Fail loudly |
| P-17 | Manifest JSON `{"version":1,"files":{path:{kind,hash,sources}}}`; state JSON similar | Versioned, extensible for D58 corrections |
| P-18 | PDF page marker heading `## Page N`, physical 1-based (PDF-2, PDF-6) | Linkable as [[doc.pdf.md#Page 3]]; also owner question Q-PDF-1 |
| P-19 | PDF text clean-up: LF, strip trailing whitespace, collapse blank runs, NFC, no de-hyphenation (PDF-5) | Faithful text for quote verification |
| P-20 | Pages with < 20 non-whitespace chars are listed for the scan converter; marker kept; one companion per PDF (PDF-3, PDF-7) | Also owner question Q-PDF-2 |
| P-21 | PDF `model` field: `PyMuPDF <version>` (PDF-4) | A library upgrade can trigger reprocessing |
| P-22 | Encrypted/corrupt/empty PDFs raise ConversionError; no companion (PDF-8) | X-9 error policy |
| P-23 | Converters only read sources; they write no files | Writes go through P-7 |
| P-24 | Python pin expressed as `>=3.12,<3.13`; `.python-version` = 3.12 | D64 |
| P-25 | Renames reported as deleted + new (SCAN-13) | Simple; hash-based move detection can come later |
| P-26 | No file watcher in v1; scan at launch (SCAN-14) | D12 user-initiated sync |
| P-20a | PDF page with no text = marker line alone; one blank line between sections | Consistent layout, one trailing newline |
| P-22a | "Corrupt" PDF includes a repaired file that then errors while reading pages; xref-only damage converts | Truncated PDFs silently lose text |
| P-27 | `commit_state` accepts `{path: hash}`; a file whose hash changed since processing is not recorded | Edits during a sync aren't lost |
| P-28 | `commit_state` applies the scan's source filter and takes `include_hidden`; malformed paths raise | One definition of "source" |
| P-29 | Empty commit creates the state file; corrupt state makes commit raise StateError | Never silently overwrite |
| P-9r | `.archivist` folders excluded at any depth | App data is never a note |
| P-15r | `errors` alone don't make `stale` true | Unreadable files aren't fixed by a sync |
| P-30 | NFD on-disk names are found by their NFC path | macOS/Linux name forms |
| P-31 | Manifest `version` must be integer 1; unknown fields/kinds raise ManifestError | Fail loudly |
| P-32 | State dir = SHA-256 of the resolved root path (UTF-8) | Stable per notes folder |
| P-33 | Orphan check: a source "exists" if any file or folder is at that path | Simple, filesystem-only |
| P-34 | Shared renderer: fixed key order, `extra` keys (e.g. aliases) before `generated` | Byte-exact generated files |
| P-35 | YAML values written plain when safe, else JSON-style double-quoted; no YAML library | Valid YAML without a new dependency |
| P-36 | D60 collision ladder: reuse a same-kind manifest entry, skip user files and other kinds | Stable names across regenerations |
| P-37 | Helper refuses to overwrite a user-corrected file (EditedFileError) unless the caller opts in | D58 corrections are reapplied by Writers |
| P-38 | Atomic write, then manifest record with the written bytes' hash | D15 |
| P-39 | Caller saves the manifest once per batch | Avoids rewriting the manifest per file |
| P-40 | Unchanged content isn't rewritten; `generated` not bumped | X-4; no needless sync churn |
| P-41 | `remove_generated` refuses paths not in the manifest | D8 |
| P-42 | MuPDF error printing turned off process-wide at import | Library noise must not corrupt CLI/API stdout |
| P-43 | PDF conversions serialised behind a module lock | PyMuPDF isn't thread-safe |
| P-44 | ConversionError messages capped at 500 chars; no size/page/time limits yet | Pending Q-PDF-3 |

## Dependencies

Approved: maturin, PyO3, pytest, Typer, pydantic v2 (D51), Rust walkdir/sha2/serde/serde_json (D52), platformdirs (D53), full txtai with torch (D49), PyMuPDF (D62), pywhispercpp and faster-whisper for the benchmark (D63), official llama-cpp-python CUDA wheels (D64).
Awaiting confirmation: see Q-CAT-3 and Q-AUD-1.

## Questions for the owner — batch for Model catalog/probe, PDF, Audio

Each has a proposed default; work continues on the default where it's cheap to change.

- **Q-CAT-1 (CAT-3):** Choose each task's model by benchmark on this machine (accuracy first, then speed, must fit the 4 GB budget) from the licence-checked candidates in docs/research/models.md? Default: yes.
- **Q-CAT-2 (CAT-7):** In v1, support only NVIDIA (CUDA); AMD/Intel/Apple GPUs and no-GPU machines get a clear "not supported yet" message (consistent with D66)? Default: yes.
- **Q-CAT-3 (CAT-8):** Approve nvidia-ml-py (BSD) for VRAM/driver detection and psutil (BSD) for RAM/CPU? Default: yes.
- **Q-CAT-4 (CAT-9, D6):** Model files: on first run, after the user confirms, download them from Hugging Face into the app-data folder and verify their hash; `ARCHIVIST_MODELS_DIR` points to pre-downloaded files instead. Default: yes.
- **Q-CAT-5 (D70):** While answering, must the embedding model, reranker and answer model all fit together in the 4 GB GPU budget, or may the embedding model and reranker run on CPU so that the answer model gets more VRAM? Default: all three on GPU when they fit; otherwise embedding and reranker on CPU, decided by benchmark.
- **Q-CAT-6 (CAT-12, D17):** "Capable enough" for the model-based support check: enable it for an answer model only if it measurably improves sourcing accuracy on the evaluation set. Default: yes.
- **Q-PDF-1 (PDF-2):** Page markers in PDF companions are visible headings `## Page 3` (linkable from citations). Default: yes; already being built.
- **Q-PDF-2 (PDF-3):** Mixed PDFs: decide per page; pages without a text layer go to the scan converter; one companion per PDF. Default: yes; already being built.
- **Q-PDF-3:** limits for huge or hostile PDFs (file size, page count, time)? A decompression bomb can exhaust memory or hang a conversion. Default: no limits for now; later run conversions in a child process with a timeout if it becomes a problem.
- **Q-AUD-1 (AUD-2):** Decode audio with PyAV (bundled FFmpeg libraries; faster-whisper already uses it), not a system ffmpeg the user must install. Default: PyAV.
- **Q-AUD-2 (AUD-3):** Transcript format: one line per segment, `[HH:MM:SS] text`. Alternative: a `## HH:MM:SS` heading every ~30 s (directly linkable). Default: per-segment lines.
- **Q-AUD-3 (AUD-4):** Transcribe in the spoken language (auto-detected), record `language:` in the header; no translation. Default: yes.
- **Q-AUD-4 (AUD-5):** No absolute word-error-rate bar; the benchmark winner is chosen per D63 and later model changes must not regress. Default: yes.
- **Q-AUD-5 (D39, D42):** The audio benchmark needs known-text audio now. Pick the test books now? Default: Alice's Adventures in Wonderland (famous) + The Gold of Fairnilee (obscure, shortest), using their LibriVox recordings (downloaded into a git-ignored fixtures folder).
- **Q-WRT-0 (Writers, D58):** repairing structure and reapplying corrections requires parsing YAML frontmatter. Approve PyYAML (MIT) as the parser? Default: yes.
- **Q-ENV-1:** The GPU devices aren't visible inside the agent sandbox (see Environment). Can the sandbox be given access to /dev/nvidia*?
