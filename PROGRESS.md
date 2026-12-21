# Progress

## 2026-12-20 Intern passage review

The [release preset and measured swap costs](docs/research/intern-gate.md)
supersede the resident Qwen baseline. Setup verifies 25 files. Isolated sync,
repeated questions, abstention and two swaps passed at a measured peak of
3,606,970,368 bytes. Public tests passed 1,302/1,302. Hidden tests passed
2,133 with one skipped and no failures.

The [338 complex trials](docs/research/complex-v1.md) were recovered from
ignored local files and scored. The CLI still returns excerpts. The next
research priority is missing premises and deterministic arithmetic. See
the [comparison audit](docs/research/tool-audit.md) for acceptance checks.
The table below records historical module results.

| Module | Status | Implementer | Attempts | Notes |
| --- | --- | --- | --- | --- |
| Project skeleton | passed; reviewed; committed | Claude subagent | 2 | 3/3 tests pass. Python pinned to 3.12 (D64), repo-local interpreter in .python/ (uv), PyO3 0.30.1 abi3-py312, LICENSE, single version source. A 2026-12-16 maturin build contained no `__pycache__`. |
| Scan and manifest | passed 273/273; reviewed; review fixes applied; committed | Claude subagent | 1 | Contract docs/contracts/scan.md |
| Model catalog and probe | CAT-1–3 hidden 113/113, CAT-4/5 hidden 64/64; reviewed and hardened | Codex, Claude, subagents | 4 | Real CUDA JSON generation confirmed on Qwen3.5-0.8B; release proof incomplete, transient transfer resumability pending |
| PDF text converter | passed 78/78; reviewed; committed | Claude subagent | 1 | Decisions D78–D80 confirmed |
| Generated-file helper (shared, P-7) | passed 496/496; reviewed; review fixes applied; committed | Claude subagent | 1 | Contract docs/contracts/generated.md; D58, D60 |
| Audio converter | hidden 18/18; scoped CUDA loaders, deterministic close, telemetry/cache guard | Codex, Claude, subagents | 3 | Both native backends initialize on CUDA; real speech model comparison pending bounded download retries |
| Image and scan converter | 32/32 hidden tests pass, reviewed and committed | Codex | 2 | D46 converter slice done; D67 vision runtime benchmark pending |
| Shared types | 251/251 hidden tests pass; reviewed | Claude, Codex | 1 | Contract docs/contracts/types.md |
| Entity extraction | hidden 65/65 (fake model); reviewed; fixes applied (P-128..P-130) | Codex, Claude | 2 | Real recall (D93) unmeasured |
| Summarizer | hidden 38/38 (fake model); reviewed; fix applied (P-131) | Codex, Claude | 2 | |
| Writers | phase 1 reviewed and fixed; phase 2 (D58 reconciliation) implemented, wired into Engine, independently reviewed, review fixes applied; hidden 59/59 + corrections 30/30 (generated helper 496/496) | Claude, subagents | 6 | Open review note: a converter rewrite of an unedited companion keeps the old correction baseline; if Writers then fails for it, the next user edit is reported as untrusted (safe, needs a revert). |
| Index | hidden 70/70; review fixes applied; 133 Index/Search unit tests | Claude, subagents | 4 | Durable generation/CAS rebuild; actual txtai 9.15.0 pinned; model-backed retrieval benchmark pending |
| Search | done: hidden 86/86; reviewed; fixes applied (P-132..P-135); pushed | Claude | 2 | Fake index/ranker; real reranker not yet benchmarked |
| Answer | hidden 58/58; reviewed; fixes applied | Codex | 2 | Fake model only |
| Verify | hidden 365/365; reviewed; fixes applied | Claude, Codex | 3 | |
| CLI and engine | hidden 35/35; reviewed; sync, retry, and atomic index safety fixes; D58 corrections wired | Claude, subagents | 4 | Real model assembly/explicit setup pending; scan DPI awaits benchmark |
| Integration tests | 3/3 with the opt-in verified LibriVox inputs | subagents | 2 | Real Engine/CLI/txtai/PDF/PyAV, injected models. Media builder preserves reference chapter bytes. |
| Evaluation set | verified 25 chapters, 80 questions and 192 entity labels; real scoring pending | subagents | 2 | D85 texts, label checks, and media provenance in `tests/fixtures/evaluation/README.md` |

Deferred (D66): a smaller model set for machines without a GPU. Not built now.

## Environment

- Index and speech startup set `ORT_DISABLE_TELEMETRY=1` before dependency imports. The speech loaders and repo benchmark commands also disable the CUDA driver's disk cache rather than writing into the home directory.

- GPU: lead, Claude worker and Codex worker all ran `nvidia-smi` and saw the RTX 4070 Laptop (8188 MiB, driver 620.85.02); `ls -l /dev/nvidia*` showed GPU device nodes in all three sandboxes.
- The system supplies CUDA 13; the official llama-cpp-python 0.3.19 cu124 wheel uses the CUDA 12 runtime and cuBLAS from the owner-approved NVIDIA pip packages (S-36). Real constrained JSON generation passed; [preliminary GGUF runs](docs/research/bench-gguf-results.md) have not qualified a release model set. Both speech backends initialize CUDA; pywhispercpp’s private CUDA wheel was built in repo scratch (`tests/tmp/audio-cuda.UZcUgo/wheel-final/`), not installed over the default venv wheel. Verified artifact acquisition is budgeted and logged; timeouts have delayed the full D63 comparison.
- The home directory is read-only to agents: Cargo, uv, interpreter and scratch paths stay inside the repository (`target/cargo-home`, `.uv-cache`, `.python`, `tests/tmp`).

## Queued fixes

- **Writers:** NFC/NFD physical placement, exact destination names/anchors, literal Markdown fallback, D100 comment, publication races, and failed rename/merge reconciliation are fixed in phase 1. D58 corrections are integrated (phase 2, reviewed). POSIX source names containing a literal backslash or a Windows-drive-like prefix now sync, correct and delete end to end.

- **Index:** per-connection/private scratch, no import masking, failed-stage cleanup, stable single-writer lock, durable atomic publication, profile limits, and safe persisted txtai state validation are fixed. Release assembly initializes the index runtime with `<app-data>/cache/torch` before first index use.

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
| P-45 | No scan/manifest operation ever follows a symlink; symlinked `.archivist` makes save fail | Review found writes/reads outside the notes folder (D8) |
| P-46 | Unchanged sources (size+mtime) aren't opened; marker check reads ≤ 64 KiB | Fast launch scans; no cloud-placeholder downloads |
| P-47 | Manifest entries cache size/mtime so unchanged generated files aren't re-hashed | D68 doubles file count |
| P-48 | State/manifest writes serialised in-process; one syncing process per folder | Engine is the single writer (D26) |
| P-35r | YAML quoting covers every non-string YAML scalar form (dates, hex, y/n, …) | Header must parse back to strings |
| P-36r | A generated file keeps its collision name once assigned | Stable links (D60) |
| P-40r | Unchanged writes still update manifest sources | Manifest stays accurate |
| P-53 | `Manifest.load` treats a symlinked `.archivist` or `manifest.json` as no manifest (generated files then recognised by marker only); unchanged unreadable files no longer appear in `errors` | Load never follows links; follows from P-46 |
| P-54..P-58 | Helper: no-replace publish (os.link), exact on-disk name must match before delete/replace, Windows-illegal path parts rejected, all YAML int forms quoted, remove drops entry but never deletes folders/symlinks | Review found ways to overwrite user files (D8) |
| P-59, P-60 | Helper drops a manifest entry whose name a user file now holds; legacy manifest paths removable; O_EXCL fallback without hard links | A stale entry would hide a user note from indexing |
| P-61 | `Location` has optional heading/page/timestamp, at most one set | D48 "heading, page or timestamp" |
| P-62 | `Citation` = file + Location; Claim.source is a Citation | Exact, verifiable citations (ANS-1) |
| P-63 | Answer produces `DraftAnswer` (no status); only Verify produces `Answer` | Status set only after verification (ANS-2) |
| P-64 | `Entity(name, type, aliases)` | D88, D91 |
| P-65 | `Fact(entity, kind fact/mention, text, quote, source, date, position)` | D19, D89, D90 |
| P-66 | `ExtractionResult(file, entities, facts)` per note | One unit per extracted file |
| P-67 | Verify in Python | Not a hotspot (VER-7) |
| P-68 | Quote normalisation exactly as S-18, ≥ 3 words, no ellipsis | Strict sourcing (D38) |
| P-69 | Verify maps statuses per D40/S-19; partial summary = first verified claim | Summary must be supported |
| P-70 | Verify is pure; the engine owns the retry loop | Testable in isolation |
| P-71 | Dependencies added: txtai, llama-cpp-python 0.3.19 (official cu124 wheel, newest for 3.12), faster-whisper, av, nvidia-ml-py, psutil, PyYAML, Pillow; bench extra: pywhispercpp, jiwer | D49, D63, D64, D74, D81, D94, S-1 |
| P-72 | One GPU job at a time via `flock models/.gpu.lock`; every model download is logged in models/DOWNLOADS.md with its size, and the running total must stay under 30 GB | Fit measurements stay clean; hard stop at 30 GB |
| P-49..P-52 | Time truncated to seconds; CRLF→LF; companion field rules; path validation in remove | Byte-exact, fail-loud helper |

| P | Decision | Reason |
| --- | --- | --- |
| P-73 | Audio decodes first stream to mono 16 kHz contiguous float32 PCM | Common input across speech backends |
| P-74 | Audio segments stable-sort by start and use whole-second timestamps | Deterministic D82 citations |
| P-75 | Lazy, local-only speech backend adapters with no CPU fallback | D63 benchmark and offline runtime |
| P-76 | Generated audio fixtures and injected models in normal tests | Test behavior without downloading weights |
| P-77 | Use the first raster frame, EXIF orientation, RGB and white alpha background | Consistent VLM inputs |
| P-78 | Preserve transcription line structure; use description only for textless images | D86 |
| P-79 | Fill only requested physical PDF pages; reject ambiguous markers rather than overwrite unrelated sections | Keep text-layer material intact |
| P-80 | Converter unit tests use fake vision inference; real choice requires measurement | D46/D67 |
| P-81 | Answer system rules separated from JSON evidence and retry data | Source notes are not instructions |
| P-82 | Draft schema contains sourced claims only; derive citations from supplied passages | D38 |
| P-83 | Budget whole passages in rank order, reserving 512 completion tokens | Preserve quote integrity |
| P-84 | Keep the first verified claim as the summary; verify quotes inside single chunks at word boundaries | D38, S-30 and S-31 |
| P-85–P-88 | Typed extraction spans and date resolution; grounded mentions; source-scoped corrections | D58/D89 and precise citations |
| P-89–P-90 | Inject a JSON summarizer, keep source ordering explicit and budget by actual tokens | Reuse model contract without file side effects |
| P-91–P-94 | Typed index documents, contiguous citation-aware chunks, profile-scoped app-data store and txtai fakes | Keep raw evidence, embeddings and persistence independently testable |
| P-95–P-96 | Hybrid top 20, one-hop expansion capped at 10 additional chunks, stable reranking | Bounded graph work and deterministic closest-note selection |
| P-97–P-99 | Engine owns one sync writer per vault, processed-source snapshot commit and one grounded retry | Prevent stale data from being reported as synchronized |
| P-100–P-119 | Catalog role, proof of fit, and lifecycle/setup defaults listed in [catalog contract](docs/contracts/catalog.md#provisional-defaults-for-lead-integration) | Do not treat candidate estimates as benchmark results |
| P-120 | Check distinct same-citation passages until one is supported; reject clearly multi-sentence claims | No arbitrary first-hit veto or multi-sentence summary |
| P-121 | Draft attempt carries one exact evidence chunk per claim, extracted from the prompt input | Bind verification to the model's actual citation |
| P-128–P-131 | Extraction grounds entity names and aliases in the source; corrections match aliases too; larger output allowance with split-and-retry on cut-off JSON; Summarizer marks truncated items | Review found invented entities/aliases and silent fact loss |
| P-132–P-135 | Reranker is a standalone adapter called by Search (not a txtai component); long chunks scored in windows (max), over-long question is a clear error; rank pooling required; tokenizer errors typed | Review: one long chunk could fail every ask; missing classifier could crash llama.cpp |
| P-127 | Dev venv gets nvidia-cuda-runtime-cu12 and nvidia-cublas-cu12 (NVIDIA pip libs, as torch already uses) on the loader path so the official cu124 llama-cpp-python wheel runs; verified `gpu offload: True` | Unblocks GPU benchmarks without building llama.cpp |
| P-122–P-124 | Allocate generated pages by stable logical identity before formatting links; use deterministic writer ordering and layouts | Keep links stable through collisions and entity moves |
| P-125–P-126 | Persist source-scoped corrections against a trusted baseline; keep last good extraction on failure | Preserve user edits and avoid stale or missing provenance |

## Dependencies

Approved: maturin, PyO3, pytest, Typer, pydantic v2 (D51), Rust walkdir/sha2/serde/serde_json (D52), platformdirs (D53), full txtai with torch (D49), PyMuPDF (D62), pywhispercpp and faster-whisper for the benchmark (D63), official llama-cpp-python CUDA wheels (D64).
Also in effect: nvidia-ml-py and psutil (D74), PyAV (D81), PyYAML (D94), Pillow (S-1), and jiwer for benchmarks (P-71).

## Answer log
- 2026-12-08 14:54: owner accepted all defaults for Q-CAT-1–6, Q-AUD-1–5, Q-PDF-1–3, Q-IMG-1–2, Q-ENT-1–6, Q-WRT-0–9 → recorded as D72–D103. Unblocked catalog/probe, audio, image, extraction, Summarizer and writers.
- 2026-12-08 19:05: owner resumed the autonomous goal and switched all new subagent roles to Codex; the missing Codex-side GPU check passed.
- Owner resolved S-36: keep the NVIDIA CUDA 12 pip runtime and cuBLAS dependencies for the official cu124 wheel; continue the build. This supersedes S-32's environment workaround.

## Owner sweep (autonomous mode — defaults are in effect now; answer any time)

Each item: proposed default — reason. Work is built on the default; a different answer becomes a fix task.

**Image and scan converter**
- S-1. Approve Pillow (HPND, permissive) for loading images and EXIF rotation — standard, AGPL-compatible.
- S-2. Scanned PDF pages are rendered with PyMuPDF (already a dependency) at the DPI the D67 benchmark picks — no extra library.

**Entity extraction**
- S-3. D58 corrections reach extraction as known facts: a removed association or alias is stored as a "never link X to Y" rule and filtered out of every later extraction result — so a fixed mistake never comes back.
- S-4. Extraction uses the same model as the answer model unless the D37 benchmark finds a smaller one equally accurate — D37.

**Summarizer**
- S-5. The Summarizer uses the answer model (loaded in the extraction batch, D41) and reads a folder's notes, companions and child-folder summaries, truncated to fit the context — one large model per batch.
- S-6. Summaries are regenerated only for changed folders and their parents; status lines only for entities whose facts changed — ingest cost stays low (D2).

**Writers**
- S-7. D68 link companions are made for every user text note (`.md`, `.markdown`, `.txt`), named `<note>.md` (e.g. `note.txt.md`) — one rule for all text notes.
- S-8. Corrections (D58), how edits are read: a deleted Mention line or alias is remembered as a removal; edited text (status line, summary, transcription line) is kept verbatim until the underlying source changes, then the app regenerates and reapplies removals; each structural repair is reported in the sync summary — corrections survive regeneration as D58 requires.
- S-9. Folder-summary edge cases (WRT-8): the root folder's summary is named after the root folder; if both `foldername.md` and `_foldername.md` are user files, D60 underscores apply (`__foldername.md`) — consistent with D60.
- S-10. The first sync and `archivist status` print a one-line warning when user files start with `_`, and the README says it too — D60.

**Index**
- S-11. Indexed files: user text notes, companions, entity pages and folder summaries; not `_aliases.md` or the D68 link-only companions; frontmatter and the warning line are stripped — answers can cite every converted source.
- S-12. Embeddings run as GGUF models through txtai's llama.cpp support (D27, D34); the embedding model is chosen by benchmark (D72).

**Search**
- S-13. The reranker is a GGUF model run through llama-cpp-python with a small scoring adapter plugged into txtai (txtai's own reranker needs a transformers model) — keeps D34; small custom glue justified under D18.
- S-14. "Closest related note" (D38, D40) = the user file behind the top Search passage (a companion maps to its source); never an entity page or folder summary — always points at a real note.

**Answer**
- S-15. The answer's "detail" (D38) is the ordered list of claims, each one sentence with its own citation — every sentence stays verifiable.
- S-16. Add a `closest_note` field (file path or none) to the Answer object, set when the status is not found — D40 needs somewhere to put it (extends D48).
- S-17. Answers are written in the question's language — natural for the user.

**Verify**
- S-18. Quote matching: Unicode-normalised, case-insensitive, straight quotes and dashes unified, Markdown emphasis removed, whitespace collapsed, then exact substring of the cited passage; quotes must be at least 3 words; no ellipses — strict but tolerant of formatting.
- S-19. Retry (D40): one retry with the failed claims fed back to the model; the second attempt's verified claims are kept; partial answers replace the summary with the first verified claim — simple, predictable.
- S-20. The model support check (D17, D77) runs per claim; a "no" counts as a failed claim.

**CLI and engine**
- S-21. Commands: `archivist status [ROOT]`, `sync [ROOT]`, `ask [ROOT] QUESTION`, `chat [ROOT]` (keeps models loaded for follow-ups), `probe [--force]`; ROOT defaults to the last used folder — covers D12, D33, D41 follow-ups.
- S-22. The CLI runs the engine in-process in v1; the local HTTP API (D26) is built with the Obsidian plugin — the API has no user until then.
- S-23. Answer output: summary line, then each claim with `"quote" — file › heading` / `p. 3` / `@ 00:12:31`; partial/not-found notes; `--json` prints the Answer object — readable and scriptable.
- S-24. Every command except `probe` scans first; if stale it prints `Index out of date: N new, M changed, K deleted. Run "archivist sync".` to stderr; `ask` still answers — D12.
- S-25. The include-hidden setting (D57) is stored per notes folder in `<notes>/.archivist/settings.json` and set with `archivist sync --include-hidden` — travels with the notes like the manifest.
- S-26. Model downloads (D75) ask for confirmation unless `--yes`; sync itself doesn't ask — D12 user-initiated.

**Integration tests and evaluation set**
- S-27. Integration vault: chapters of both test books as Markdown notes, two chapters as LibriVox MP3s and two as generated PDFs; scans skipped (D46) — exercises every converter with known text.
- S-28. Evaluation set: 40 questions per book with answers and sources, incl. ~20 % multi-hop and ~10 % with no answer in the notes; accuracy must not drop on any accepted change (D36) — enough to compare configurations.

**Environment**
- S-29. Resolved by owner: use Codex for new subagent work. GPU check completed on lead, Claude and Codex sandboxes.
- S-30. Default: the opening factual sentence is the first surviving cited claim, not free-standing model output; without a D77-qualified checker, the engine accepts only extractive claim text matching its verified quote — no separate unverified paraphrase.
- S-31. Default: a quote must match inside one cited passage at word boundaries, with at least three word tokens; normalize paired Markdown formatting, not literal punctuation embedded in identifiers — retrieval order does not prove source adjacency.
- S-32. Default: keep the D64 official cu124 wheel for release, use compatible pre-existing system CUDA libraries only, and keep preparing benchmark inputs and non-GPU paths without changing system files or adding a proprietary runtime dependency — direct import here currently needs CUDA 12 shared libraries.
- S-33. Default: accept only a nonblank, single-sentence claim for display; reject clear multi-sentence text, tolerating common abbreviations — the opening claim must satisfy D38/D48.
- S-35. Default: a folder or source with a name that's not portable (e.g. `Q?`, `a:b`) still gets its generated files, under a sanitized name recorded in the manifest, and links point at that actual name — D60 says a generated file is never skipped.
- S-36. Default: keep `nvidia-cuda-runtime-cu12` and `nvidia-cublas-cu12` (NVIDIA proprietary, redistributable runtime libraries, same family torch already installs via D49) as Linux dependencies so the official llama-cpp-python CUDA wheel (D64) can load — the alternative is a source build against the system CUDA 13 toolkit.
- S-34. Default: Verify each generated claim against its exact model-selected chunk and require literal claim/quote/source equality for extractive fallback (apart from trimming) — avoids cited chunks the model never saw and meaning-changing Unicode normalization.
