# Decision sheet — answer by ID (condensed from docs/research/spec-gaps.md)

Reply "accept SCAN-*" to take every proposal in a section, "SCAN-4: b" to pick an alternative, or "SCAN-4: <your text>" to replace it.
Rows marked DECIDED are already settled by the owner; in rows marked "part DECIDED", answer only the "Open:" part.
Reasoning for every ID is in docs/research/spec-gaps.md; contradictions are settled by answering the gap IDs listed with them.

## Scan and manifest

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| SCAN-1 | BLOCKING · part DECIDED | Where does the manifest live, and in what format? | DECIDED: JSON via Rust serde + serde_json. Open: `<root>/.archivist/manifest.json`, versioned `{"version": 1, "files": {…}}`. | (a) app-data folder next to the index, keyed by vault; (b) visible JSON file in vault root |
| SCAN-2 | BLOCKING | What record does scan compare against to find new/changed/deleted user files? | Separate source-state record (path → hash, size, mtime) in app-data beside index; committed after successful sync. | (a) `sources` section in the manifest (travels with notes); (b) derive state from index contents |
| SCAN-3 | BLOCKING · part DECIDED | Which hash algorithm, and how is it written? | DECIDED: SHA-256 of raw bytes via Rust sha2 crate. Open: written as `sha256:<64 lowercase hex>`. | — (algorithm alternatives superseded) |
| SCAN-4 | BLOCKING | Is "changed" decided by content hash, or also by mtime/size? | Content hash decides; size+mtime only skips rehashing, so `touch` without edit is not changed. | (a) any mtime or size change counts; (b) mtime only |
| SCAN-5 | BLOCKING | Which generated files does scan report as orphaned? | Manifest entries whose source file or folder is gone; zero-mention entity pages are left to Writers. | (a) scan also parses entity pages for zero mentions; (b) only companions are orphans |
| SCAN-6 | BLOCKING | When is the staleness flag true? | Any list (new, changed, deleted, orphaned, missing) is non-empty, or no index exists yet. | (a) also when chosen model differs from a companion's `model`; (b) also when user edited a generated file |
| SCAN-7 | BLOCKING | Which extensions are sources, and is matching case-insensitive? | Case-insensitive. Text `.md .markdown .txt`; `.pdf`; image `.png .jpg .jpeg .webp .tif .tiff .bmp .gif`; audio `.mp3 .m4a .wav .ogg .oga .opus .flac .aac`; rest ignored. | (a) add `.heic` (pillow-heif) and video containers (audio track only); (b) user-configurable list |
| SCAN-8 | BLOCKING | Which paths are skipped: hidden files/dirs, `.obsidian`, symlinks? | Skip all dot-prefixed files and dirs; never follow symlinks; generated files (SCAN-9) are not sources. | (a) follow symlinks whose target stays inside root; (b) also honour `.archivistignore` (gitignore syntax, `ignore` crate) |
| SCAN-9 | BLOCKING | Is a file "generated" by manifest entry, YAML marker (X-3), or both? | Manifest is authoritative; YAML marker is the fallback when the manifest is missing or lost. | (a) manifest only; (b) marker only |
| SCAN-10 | BLOCKING | User edited a generated file (not _aliases.md): how reported; does sync overwrite? | Report in an `edited` list; sync leaves it untouched and warns (D15 permits overwrite: owner's call). | (a) overwrite on next sync (D15 literal); (b) treat like _aliases.md: user version authoritative |
| SCAN-11 | BLOCKING | User deleted a manifest-listed file: recreate it or respect the deletion? | Report in a `missing` list; recreate it on the next sync. | (a) respect deletion; drop from manifest until its source changes; (b) recreate only companions |
| SCAN-12 | MINOR | What path format do scan results use? | Vault-relative, `/` separators, Unicode NFC, sorted ascending (X-7). | (a) absolute `Path` objects |
| SCAN-13 | MINOR | How are renames and moves reported? | As deleted + new. | (a) detect by hash, report `moved`; rename companion instead of re-transcribing |
| SCAN-14 | MINOR | Is a file watcher in v1 (D32 says watching; D12 user-initiated)? | No watcher in v1; scan runs at launch. | (a) engine (D26) watches and updates the staleness flag live |
| SCAN-15 | MINOR | How are unreadable files or files changing mid-scan handled? | List them in `errors` with a message and continue. | (a) abort the scan |
| SCAN-16 | MINOR | Expose PyO3 classes directly or wrap them in Python typed objects? | Thin Python wrapper returning the same typed-object kind as other modules (X-1). | (a) `#[pyclass]` objects with getters |

## Cross-cutting

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| X-1 | BLOCKING · part DECIDED | How are typed objects built so a missing/wrong field errors (D47)? | DECIDED: pydantic v2 `BaseModel`. Open: `strict=True, frozen=True, extra="forbid"`. | — (library alternatives superseded) |
| X-2 | DECIDED | Minimum Python version (pyproject `>=3.9`; txtai needs `>=3.11`)? | DECIDED: Python `>=3.11`. | — |
| X-3 | BLOCKING | Exact YAML header fields, app-owned marker, and multi-source file header? | `archivist: <kind>` (marker), `source`, `source_hash` (companions only), `model`, `generated`; entities add `aliases`; `_aliases.md`: `model: none`. | (a) prefixed keys (`archivist_source_hash`, …); (b) multi-source files carry `sources: {path: hash}` map |
| X-4 | BLOCKING | Format of "date produced", and is it bumped when content is unchanged? | ISO 8601 UTC `YYYY-MM-DDTHH:MM:SSZ` under `generated`; not bumped if nothing else changed; tests accept any timestamp. | (a) local date `YYYY-MM-DD`; (b) local time with offset |
| X-5 | BLOCKING | Exact do-not-edit warning text and placement? | First line after frontmatter: `<!-- Generated by archivist. Do not edit: this file is rewritten on sync. Edit your own notes or _aliases.md instead. -->` | (a) Obsidian comment `%% … %%`; (b) visible callout `> [!warning] Generated file …` |
| X-6 | BLOCKING | Common body layout and encoding of generated files? | UTF-8 without BOM, LF, one trailing newline; body starts `# <title>` (source file, entity or folder name). | (a) no H1 title; (b) platform-native line endings |
| X-7 | BLOCKING | Path convention in typed objects, manifest and links? | Vault-relative, `/` separators, NFC, case preserved, no leading `./`. | (a) absolute paths; (b) OS-native separators |
| X-8 | BLOCKING | What if a generated file's name is taken by a user file (no marker)? | Don't write; record `name_taken` skip; source stays unconverted and is reported every sync. | (a) write `session3.m4a (archivist).md`; (b) treat the user's file as the companion |
| X-9 | BLOCKING | What is the error policy? | Per-file failure never stops sync: into `SyncReport.errors`, no partial file, retried next sync; `ArchivistError` subclasses; validation always raises. | (a) fail fast on the first error; (b) write placeholder companions for failures |
| X-10 | MINOR | How are writes made atomic? | Temp file in the same directory, then rename. | — |
| X-11 | BLOCKING | Who writes companion files and records manifest entries? | Shared Rust-backed helper `archivist.generated.write_generated(...)` used by converters and Writers; manifest updated in one place. | (a) converters return text; Writers write everything; (b) each module writes and records itself |
| X-12 | BLOCKING | How do tests get models, avoid network, and skip without the reference GPU? | Optional `ModelHandle` arg (fakes in unit tests); `ARCHIVIST_MODELS_DIR` for pre-downloaded files; markers `model`, `reference_gpu`; no network. | (a) tests download models on first run; (b) model tests run only in a manual job |
| X-13 | BLOCKING | How does a test assert the model is fully in GPU memory (D36)? | `ModelHandle` exposes `fully_on_gpu: bool` and `vram_bytes_used: int`, measured with NVML around the load. | (a) external nvidia-smi measurement only; (b) parse llama.cpp's load log |
| X-14 | BLOCKING | Which operating systems must v1 support? | Linux and Windows; macOS best-effort. | (a) Linux only for v1; (b) all three from the start |
| X-15 | MINOR | How are non-UTF-8 text notes read? | Try UTF-8, fall back to `charset-normalizer` (MIT) detection. | (a) skip with an error |
| X-16 | MINOR | What are the hidden-test directory names? | `scan catalog pdf audio image extraction writers index search answer verify cli engine integration`. | — |
| X-17 | MINOR | What logging approach is used? | Stdlib `logging`; no telemetry; no network calls except the CAT-9 download. | — |
| X-18 | MINOR | Which Reor parts are reused (D29, D31)? | None until a concrete txtai gap is found; each reuse needs owner confirmation. | — |

## Model catalog and probe

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| CAT-1 | BLOCKING | Catalog (D16) file format, location and field names? | `archivist/catalog.json`, shipped in the package; fields as in spec-gaps §2 interface. | (a) TOML (needs `tomli` below 3.11); (b) Python module constant |
| CAT-2 | BLOCKING | What is the fixed list of task names? | `speech`, `vision`, `embedding`, `reranker`, `answer`, `extraction`; `extraction` may resolve to the answer entry (D37). | (a) drop `extraction`, always use `answer` (D13 literal); (b) add separate `verify` task (D17) |
| CAT-3 | BLOCKING | Which concrete models are catalog entries per task (D18)? | Owner approves a short licence-checked ladder per task: whisper tiny→large-v3-turbo, GGUF VLMs+mmproj, embedding, reranker, 2–3 Q4 instruct. | (a) start with exactly one model per task and grow; (b) lead researches candidates, owner picks |
| CAT-4 | BLOCKING | How is "fits fully in GPU memory" computed? | Catalog `vram_bytes` (weights + KV cache + buffers) ≤ total VRAM − max(512 MiB, 10 %) headroom. | (a) compare against free VRAM at probe time; (b) GGUF file size × 1.2 |
| CAT-5 | BLOCKING | Do D5 caps mean file size or footprint; is 6 GB hard; 4 a floor? | Runtime footprint (`vram_bytes`): ≤ 2 GiB per non-answer task, ≤ 6 GiB answer, no floor. | (a) file size; (b) no cap for answer beyond "fits" |
| CAT-6 | BLOCKING | Among fitting models, which is chosen (D36, D5)? | Best owner-maintained `quality_rank`; ties broken by smaller `vram_bytes`. | (a) always the largest that fits; (b) separate `speed_rank` within an accuracy band |
| CAT-7 | BLOCKING | What happens with no GPU or a non-NVIDIA GPU? | NVIDIA→CUDA; AMD/Intel→Vulkan; Apple→Metal, budget 60 % RAM; none→CPU with minimum viable models and a warning. | (a) on CPU, best model fitting in RAM − 2 GB; (b) refuse to run without a supported GPU |
| CAT-8 | BLOCKING | How is hardware detected, and what fields does `HardwareInfo` have? | VRAM via `nvidia-ml-py`, RAM/CPU via `psutil`; pure `choose_models(hardware, catalog)`; fields per spec-gaps §2. | (a) parse `nvidia-smi` output; (b) ask ggml/llama.cpp for device memory |
| CAT-9 | BLOCKING | How do model files reach the machine, given D6 "no connection"? | First run, after user confirms: download from Hugging Face to `<app-data>/models/`, verify `sha256`; `ARCHIVIST_MODELS_DIR` overrides. | (a) app prints a download list; user fetches manually; (b) models bundled with an installer |
| CAT-10 | BLOCKING | Where is the first-run choice stored, and when is hardware re-probed? | `<app-data>/config.json`: model id per task + hardware fingerprint; re-probe on fingerprint change or `archivist probe --force`. | (a) probe at every launch; (b) probe only on explicit command |
| CAT-11 | BLOCKING | How does the probe know a smaller model extracts as accurately (D37)? | Owner-set catalog flag `extraction_ok` after offline eval on test books; if none fits, use answer model. | (a) built-in mini-benchmark at first run; (b) always use the answer model for now |
| CAT-12 | BLOCKING | What makes an answer model "capable enough" to check support (D17)? | Owner-set catalog flag `can_verify` per answer entry; probe reports `verify_with_model`. | (a) parameter-count threshold (e.g. ≥ 7B); (b) always run the check |
| CAT-13 | BLOCKING | May embedding and reranker stay resident beside the answer model, and where? | "One at a time" covers large models only; embedding and reranker stay resident on CPU, or GPU if VRAM remains. | (a) strict one-at-a-time (three loads per question); (b) all three on GPU if the sum fits, else swap |
| CAT-14 | MINOR | What context length is used for LLM `vram_bytes`? | 8192 tokens for answer, 4096 for extraction. | (a) per-entry value in the catalog |
| CAT-15 | MINOR | What units does catalog `input_limit` use? | Tokens for llama.cpp models; unused for speech (whisper windows internally). | (a) seconds for speech |

## PDF text converter

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| PDF-1 | BLOCKING | Which PDF text-extraction library? | `pypdfium2` (Apache-2.0/BSD-3): fast, and also renders pages for scanned PDFs (IMG-4). | (a) PyMuPDF (AGPL-3.0, best layout fidelity); (b) pdfminer.six (MIT, pure Python, slow); (c) Rust `pdf-extract`/`lopdf` (D45) |
| PDF-2 | BLOCKING | What is the exact page-marker format? | Heading `## Page N`, N = 1-based physical page; linkable as `[[doc.pdf.md#Page 3]]`. | (a) HTML comment `<!-- page 3 -->` (invisible, not linkable); (b) bold `**Page 3**` after `---` |
| PDF-3 | BLOCKING | When does a PDF have a text layer; are mixed PDFs split per page? | Per page: < 20 non-whitespace chars → vision model; one companion per PDF; `model` names both tools. | (a) whole-document decision (any text ⇒ text path); (b) scanned if over half the pages lack text |
| PDF-4 | BLOCKING | What goes in YAML `model` when no model is used? | Library name and version, e.g. `pypdfium2 4.30.0`, so an upgrade can trigger reprocessing. | (a) constant `text-layer`; (b) omit the field for PDFs |
| PDF-5 | MINOR | How is extracted text cleaned up? | Library text per page, LF, trailing whitespace stripped, form feeds removed, no de-hyphenation. | (a) de-hyphenate and re-flow wrapped lines into paragraphs |
| PDF-6 | MINOR | Physical page index or printed page labels? | Physical, 1-based. | (a) page labels where present |
| PDF-7 | MINOR | How are empty pages handled? | Keep the marker with an empty body. | (a) omit them |
| PDF-8 | MINOR | How are encrypted or corrupt PDFs handled? | No companion; raise `ConversionError` and record it per X-9. | (a) companion holding only the header and an error note |

## Audio converter

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| AUD-1 | BLOCKING | Which whisper.cpp binding? | `pywhispercpp` (MIT): in-process, can be built with CUDA. | (a) whisper.cpp CLI via subprocess (not in-process); (b) other Python bindings |
| AUD-2 | BLOCKING | How are non-WAV formats decoded to 16 kHz mono PCM? | `ffmpeg` on PATH as a required external tool; decodes every SCAN-7 audio format. | (a) PyAV (BSD, bundles FFmpeg libraries); (b) soundfile/libsndfile (no m4a/aac) |
| AUD-3 | BLOCKING | What is the exact timestamp format and granularity? | One line per segment `[HH:MM:SS] text`; segment start floored to the second; hours always zero-padded. | (a) `## HH:MM:SS` heading every ~30 s, grouping segments; (b) `[00:12:31.200 --> 00:12:35.900] text` |
| AUD-4 | BLOCKING | What language is the transcript in? | Auto-detect, transcribe in the spoken language (no translation); header records `language: <code>`. | (a) a configured language; (b) always translate to English |
| AUD-5 | BLOCKING | What accuracy must the speech model reach on the D42 audio books? | WER ≤ 15 % against book text after normalisation, on the reference machine. | (a) relative only: no regression vs previously accepted model; (b) stricter ≤ 10 % |
| AUD-6 | MINOR | How is silent, empty or very short audio handled? | Header + empty body. | (a) no companion and a recorded error |
| AUD-7 | MINOR | How are very long recordings handled? | Rely on whisper.cpp's internal windowing; no app-level splitting. | (a) split at silences |
| AUD-8 | MINOR | Keep the recording date from audio metadata (ENT-3)? | Store `recorded: YYYY-MM-DD` in the header when the container has a creation date. | (a) ignore it |

## Image and scan converter

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| IMG-1 | BLOCKING | Which binding runs the VLM (txtai's llama.cpp path may not accept images)? | `llama-cpp-python` (MIT) directly, with its multimodal chat handler and the mmproj file. | (a) llama.cpp multimodal CLI via subprocess; (b) only txtai's pipeline (feasibility unverified) |
| IMG-2 | BLOCKING | What does an image companion contain, especially with no visible text? | Verbatim Markdown transcription of visible text; if none, `## Description` with one short paragraph. | (a) transcription only (empty body if no text); (b) always transcription and description |
| IMG-3 | BLOCKING | Do scanned-PDF companions carry page markers? | Yes, the same `## Page N` markers as PDF-2. | (a) one companion per page (`doc.pdf.p3.md`); (b) no markers; file-level citations only |
| IMG-4 | BLOCKING | Which library and resolution rasterise scanned PDF pages? | pypdfium2 at 200 DPI, long side capped at the VLM's maximum image size. | (a) 300 DPI (slower, better for small handwriting); (b) pdf2image + poppler (GPL, heavier install) |
| IMG-5 | MINOR | HEIC support and EXIF orientation? | Apply EXIF rotation; HEIC (`pillow-heif`) only if the owner adds it to SCAN-7. | — |
| IMG-6 | MINOR | Who owns the transcription prompt text? | Implementer drafts it; owner reviews it. | — |
| IMG-7 | MINOR | What is accepted while D46 skips scan and handwriting tests? | File structure only: header, page markers, non-empty body on a typed-text image. | — |
| IMG-8 | MINOR | Mixed PDFs: does the image converter fill only textless pages in the PDF companion? | Yes, one companion per PDF. | — |

## Entity extraction

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| ENT-1 | BLOCKING | Exact typed objects and fields for entities, aliases and dated facts? | `ExtractionResult`, `Entity`, `Fact`, `Citation` as in the spec-gaps §6 interface. | (a) flat list of facts, each carrying `entity`; (b) entities only; Writers derive facts |
| ENT-2 | BLOCKING | Is the set of entity types fixed? | Open: lowercase free-text type; prompt suggests person, place, organisation, item, event, quest, creature. | (a) a fixed enum; (b) no types |
| ENT-3 | BLOCKING | Where does a fact's date come from? | Frontmatter `date`/`created` → ISO date in file name → source's mtime; `YYYY-MM-DD`; ties by natural-sort path, then position. | (a) no dates: order by natural path, print note name; (b) dates the model finds in text, incl. in-fiction |
| ENT-4 | BLOCKING | What is one "mention" (D19)? | One line per distinct extracted fact; a note only naming the entity gets one "mentioned" line. | (a) one line per (entity, note) summarising that note's facts; (b) one line per textual occurrence |
| ENT-5 | BLOCKING | Are entities vault-wide or per directory, and how are names merged? | Vault-wide, keyed by case-folded NFC name; merges from extracted aliases + _aliases.md (user-edited wins); homonyms not split. | (a) scoped per top-level folder (e.g. per campaign); (b) model-assisted disambiguation |
| ENT-6 | BLOCKING | Which module and model write the entity status line (D19)? | Extraction's `summarise_entity(...)`, run in the extraction batch for entities whose facts changed; Writers only format. | (a) Writers call the model; (b) no model: the most recent fact verbatim |
| ENT-7 | BLOCKING | Which files are extraction inputs? | User text notes and companions; never entity pages, folder summaries or _aliases.md. | (a) also folder summaries; (b) user notes only (companions excluded) |
| ENT-8 | BLOCKING | How is a fact's source location (heading, page, timestamp) determined? | Model returns a verbatim quote; code finds it (VER-1 normalisation) and derives location; unfound quotes dropped. | (a) model returns the location directly; (b) location = the chunk the text came from |
| ENT-9 | BLOCKING | How are tests deterministic, and what recall must the real model reach? | Injectable model handle (fakes); real-model tests at temperature 0, fixed seed, recall ≥ 80 % of hand-labelled list. | (a) real-model tests only; (b) relative acceptance only (no regression) |
| ENT-10 | MINOR | How are notes longer than the extraction context handled? | Split by headings into windows and merge results. | (a) truncate |
| ENT-11 | MINOR | What output format does the extraction model produce? | JSON constrained by a llama.cpp grammar/JSON schema. | (a) free text plus a parser |
| ENT-12 | MINOR | In what language are entity names stored? | As written in the note. | (a) normalise to English |

## Writers

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| WRT-1 | BLOCKING | Which directory holds an entity page `_Name.md`? | Lowest common ancestor folder of all mentioning notes; page moves (delete + create) when its mention set widens. | (a) folder of the earliest mention; (b) always the vault root (effectively one _aliases.md) |
| WRT-2 | BLOCKING | What is the exact layout of an entity page? | Header (+`aliases`), warning, `# Name`, `**Status:** …`, `Your note: [[…]]`, `## Mentions` with `- date — fact — [[source]]` lines. | (a) status line in frontmatter (`status:`); (b) mentions as a Markdown table |
| WRT-3 | BLOCKING | How do generated pages link to user notes, given D24's first clause? | D24 limits only entity links; wikilink `[[path#heading\|stem › heading]]`; companion sources link to the companion. | (a) plain Markdown links (D24 holds literally); (b) link only companions/entity pages; user notes in plain text |
| WRT-4 | BLOCKING | Which user note is "the user's own note" for an entity (D20)? | Any vault note whose stem equals the name or an alias (case-folded, NFC); several → link all, sorted by path. | (a) same folder as the entity page only; (b) also notes whose frontmatter `aliases` contain the name |
| WRT-5 | BLOCKING | Where do D9 wikilinks go in companions, and for plain Markdown notes? | Append `## Entities` to each companion, one `[[_Grimble\|Grimble]]` per line, sorted; plain notes get no outgoing links. | (a) link-only companion for every Markdown note (`note.md.md`); (b) inline links on first mention in companion text |
| WRT-6 | BLOCKING | How are entity-page wikilinks written when the file name isn't unique? | Bare `[[_Grimble\|Grimble]]` if unique in vault, else vault-relative path (Obsidian's shortest-path rule). | (a) always the vault-relative path; (b) always the bare name |
| WRT-7 | BLOCKING | What generates folder summaries; what is their layout and prefix line? | Model call `summarise_folder` writes 1–3 sentences; first line after H1 is the prefix; then `## Contents` links. | (a) no model: mechanical list of files, headings, entities; (b) summary only, without a contents list |
| WRT-8 | BLOCKING | How are folder-summary name edge cases handled? | Root named after root dir; own files aren't "taken"; both names user-owned → skip+warn; entity clash → `_X (folder).md`; no later renames. | (a) on collision the entity page gets the suffix; (b) folder summaries always use `_foldername.md` |
| WRT-9 | BLOCKING | Exact `_aliases.md` format, and how does the user merge/un-merge? | Header, "you may edit" comment, `# Aliases`, lines `- Name: alias, alias`; move an alias to re-assign, delete to un-merge. | (a) YAML mapping inside a code block; (b) a Markdown table |
| WRT-10 | BLOCKING | After the user edits `_aliases.md`, what happens to later-discovered entities? | File never written again; new aliases live only on entity pages; `archivist status` lists entities not in it. | (a) append new lines at the end; (b) write a sibling proposal file to merge by hand |
| WRT-11 | BLOCKING | Does `_aliases.md` carry the do-not-edit warning? | No; it carries the "you may edit" comment and keeps the YAML header. | (a) the same warning as other files; (b) no comment at all |
| WRT-12 | BLOCKING | When a note changes or is deleted, are its old Mention lines removed? | Rebuild pages from full fact set in an app-data fact store; stale mentions vanish; zero-mention pages deleted as orphans. | (a) append-only, stale lines struck through; (b) parse existing Mention lines as the fact store |
| WRT-13 | BLOCKING | How are entity names turned into file names? | Replace `\ / : * ? " < > \| # ^ [ ]` with `-`, collapse spaces, trim dots/spaces, NFC, cap 100 chars; case-only variants merge. | (a) slugify to ASCII (`_grimble-the-great.md`); (b) keep the name; refuse names with illegal characters |
| WRT-14 | MINOR | In what order are Mention lines listed? | Oldest first (latest state at the bottom). | (a) newest first |
| WRT-15 | MINOR | Rewrite a file whose content is unchanged? | Skip the write (no date bump). | (a) always rewrite |
| WRT-16 | MINOR | Rust vs Python split for Writers? | Python first; move to Rust if profiling shows writing is a bottleneck (D45). | (a) Rust from the start |

## Index

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| IDX-1 | BLOCKING · part DECIDED | Where in app-data is the index, keyed how per vault, redirected how in tests? | DECIDED: app-data path via Python platformdirs. Open: `user_data_dir("archivist")/indexes/<16 hex of sha256(abs root)>/`; `data_dir` arg; `ARCHIVIST_DATA_DIR` override. | (a) one index shared by all vaults; (b) keyed by a vault id stored in `.archivist/` |
| IDX-2 | BLOCKING | Which files are indexed? | User text notes, companions, entity pages, folder summaries; not `_aliases.md`; frontmatter and warning stripped. | (a) exclude entity pages; reach them only via the graph; (b) index frontmatter too |
| IDX-3 | BLOCKING | How is text chunked? | Split on headings, page markers, timestamp lines; pack to ≤ chunk size, no overlap; each chunk carries its `Location`. | (a) fixed size with overlap (txtai segmentation); (b) sentence-based packing |
| IDX-4 | BLOCKING | How is "largest safe size minus headroom" computed (D16)? | Catalog `input_limit` − 64 headroom tokens, counted with the embedding tokenizer; over-long prefix truncated. | (a) headroom computed per chunk from the actual prefix; (b) 10 % safety margin plus headroom |
| IDX-5 | BLOCKING | Exact contextual-prefix format; is it part of `Passage.text`? | `"{file} \| {folder} \| {folder summary line}\n"` for embedding and keyword scoring only; `Passage.text` is the raw chunk. | (a) prefix stored in the text; (b) prefix without the folder-summary line |
| IDX-6 | BLOCKING | Is the graph built from explicit wikilinks only, or also txtai similarity? | Explicit links only (companion → entity, entity → source notes). | (a) txtai's semantic graph plus wikilinks; (b) semantic graph only |
| IDX-7 | DECIDED | Is torch/transformers acceptable as a txtai dependency, given D34? | DECIDED: full txtai package, including its required PyTorch and transformers. | — |
| IDX-8 | MINOR | What is the index update API? | `update(changed, deleted)` upserts and deletes by file; changing the embedding model forces a full rebuild. | — |
| IDX-9 | MINOR | How is keyword scoring configured? | txtai's BM25 defaults. | (a) tuned BM25 parameters |
| IDX-10 | MINOR | How is the index format versioned? | Store an index format version and embedding model id; rebuild on mismatch. | — |

## Search

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| SRCH-1 | BLOCKING | What are Passage's exact field names and types? | `Passage(file: str, location: Location, text: str, score: float)`, `Location` as in ENT. | (a) optional `heading`/`page`/`timestamp` fields, at most one set; (b) a single string (`"page 3"`) |
| SRCH-2 | BLOCKING | What does `score` mean, its range, and how is the list ordered? | Reranker relevance in [0, 1] (sigmoid of logit); sorted descending; ties by file, then location. | (a) fused hybrid score before rerank; (b) raw reranker logits |
| SRCH-3 | BLOCKING | Does Search include graph expansion and reranking? | Yes: hybrid → graph expansion → rerank → top-k. | (a) a separate Rerank module; (b) rerank inside Answer |
| SRCH-4 | BLOCKING | When is "nothing found" decided; is there a score threshold in Search? | No threshold; Search always returns its top-k; "not found" comes only from Answer/Verify. | (a) Search returns an empty list below a calibrated score; (b) Answer refuses below a threshold |
| SRCH-5 | BLOCKING | What is "the closest related note" (D38, D40)? | File of the top Search passage (companion → its source); never entity page or folder summary; None if no passages. | (a) nearest note by whole-note embedding; (b) the closest entity page or folder summary |
| SRCH-6 | MINOR | What k values and fusion are used? | Hybrid top 20 (txtai weighting); 1-hop graph expansion adds ≤ 10; rerank to `top_k=8` (parameter). | (a) a token budget instead of k |
| SRCH-7 | MINOR | What seeds graph expansion? | Entity pages in hybrid results, or whose name/alias appears in the question. | (a) results only |

## Answer

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| ANS-1 | BLOCKING | What are Claim's exact fields, especially the type of `source`? | `Claim(text: str, quote: str, source: Citation)`; source = cited Passage's `file` + `location`. | (a) `source: int`, index into the passages list; (b) a full copy of the Passage |
| ANS-2 | BLOCKING | What type and status does the draft answer have? | Separate `DraftAnswer(summary, claims)` without status; only Verify produces `Answer`. | (a) `Answer` with extra status `"unverified"`; (b) `Answer` with `status=None` |
| ANS-3 | BLOCKING | Where does D38's "then detail" live, given no detail field? | Detail is the ordered claims, each one sentence with its own citation. | (a) add `detail: str`, verified sentence by sentence; (b) detail allowed but shown as unverified |
| ANS-4 | BLOCKING | Which field carries the closest related note (D38, D40)? | `closest_note: str \| None` on `Answer`, set when status is `not_found`. | (a) also set on `partial`; (b) no field; note named inside `summary` |
| ANS-5 | BLOCKING | With zero passages, does Answer call the model? | No; returns `DraftAnswer(summary="", claims=())`; Verify turns it into `not_found`. | (a) raise an error; (b) let the model say it doesn't know |
| ANS-6 | BLOCKING | What output format must the model produce; what if unparseable? | Grammar-constrained JSON `{summary, claims: [{text, quote, passage: <index>}]}`; unparseable → zero-claim draft → retry path. | (a) free text with `[n]` markers plus a parser; (b) raise on parse failure |
| ANS-7 | MINOR | In what language is the answer written? | The question's language. | (a) always English |
| ANS-8 | MINOR | How is the context budget handled? | Cut passages to fit context minus the prompt and a 512-token output reserve. | (a) fixed top-k only |
| ANS-9 | MINOR | Is "one sentence" enforced in `summary`? | Validate a single terminal punctuation mark; otherwise treat as a parse failure. | (a) no check |

## Verify

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| VER-1 | BLOCKING | How is a quote matched (normalisation, fuzziness, minimum length)? | NFKC, casefold, straight quotes, dashes → `-`, strip `*` `_` and backticks, collapse whitespace; exact substring; no ellipses; ≥ 3 words; empty fails. | (a) fuzzy: rapidfuzz `partial_ratio` ≥ 95 (MIT); (b) exact byte match |
| VER-2 | BLOCKING | Match against the cited passage or whole file; shared citations? | Concatenation of all given passages with that citation; a citation not among the passages fails. | (a) whole source text read from disk; (b) a single passage by index (needs ANS-1 a) |
| VER-3 | BLOCKING | In a partial answer, what happens to the one-sentence summary? | All claims verify → keep it; otherwise it becomes the first verified claim's text. | (a) keep the summary; only mark the answer partial; (b) summary carries its own quote, verified like a claim |
| VER-4 | BLOCKING | What are the retry semantics (D40)? | Engine owns the loop, Verify is pure; any failure → one retry with failed claims as feedback; keep second attempt's verified claims. | (a) retry only when all claims fail; (b) keep union of verified claims from both attempts; (c) retry also re-runs Search with larger k |
| VER-5 | BLOCKING | Model support check (D17): per claim or per answer; effect of "no"? | Per claim, a yes/no prompt to the resident answer model; "no" counts as a failed claim. | (a) one whole-answer check; failure makes the answer partial; (b) advisory only (logged, not enforced) |
| VER-6 | MINOR | Confirm the status mapping (D40 restated)? | All verified → `verified`; some → `partial`; none or zero claims → `not_found` with `closest_note`. | — |
| VER-7 | MINOR | In what language is Verify implemented? | Python (unicodedata, simple string operations; not a hotspot). | (a) Rust (D45) if profiling says so |

## CLI

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| CLI-1 | BLOCKING | What are the commands and arguments? | `status [ROOT]`, `sync [ROOT]`, `ask [ROOT] QUESTION`, `chat [ROOT]` (REPL), `probe [--force]`; ROOT defaults to last used. | (a) `archivist init ROOT` once, then commands take no ROOT; (b) ROOT always required |
| CLI-2 | BLOCKING | Does the CLI run the engine in-process or call the local API (D26)? | In-process via `archivist.engine` for v1; the local API arrives with the Obsidian plugin. | (a) the CLI is an API client from day one; (b) both, selected by a flag |
| CLI-3 | BLOCKING | How do follow-ups skip model reloading when `ask` is one-shot? | `archivist chat` REPL keeps models resident; one-shot `ask` reloads each time. | (a) `ask` auto-starts the background engine; (b) accept reloading in v1 |
| CLI-4 | BLOCKING | What is the exact output format, including citation rendering? | Summary, then claims with `"quote" — <source file> › heading` / `, p. 3` / `@ 00:12:31`; partial/not-found notes; `--json` prints `Answer`. | (a) Markdown with wikilinks for pasting into Obsidian; (b) text only |
| CLI-5 | BLOCKING | What are the exit codes? | 0 for any answer status; 1 runtime error; 2 usage error; `status` 0 up to date, 3 stale. | (a) non-zero exit on not found; (b) `status` always 0 |
| CLI-6 | BLOCKING | How does the launch-time staleness notice (D12) appear? | All commands but `probe` scan first; if stale, stderr `Index out of date: N new, M changed, K deleted. Run "archivist sync".`; `ask` still answers. | (a) `ask` refuses while stale; (b) only `status` reports staleness |
| CLI-7 | MINOR | Which actions ask for confirmation? | `sync` runs without confirmation; model downloads confirm unless `--yes`. | — |
| CLI-8 | MINOR | How is progress displayed? | A progress bar per batch (audio, images, PDFs, extraction, index) on stderr; `--quiet` silences it. | — |
| CLI-9 | MINOR | What does the sync summary show? | Counts of created, updated and deleted files, plus the error list (X-9). | — |

## Engine and local API

| ID | Type | Question | Proposed default | Alternatives |
| --- | --- | --- | --- | --- |
| ENG-1 | BLOCKING | Which transport and protocol does the local API use? | HTTP + JSON on 127.0.0.1, random port; port and bearer token in `<app-data>/engine.json` (user-only permissions). | (a) Unix domain socket or Windows named pipe; (b) JSON-RPC over stdio; front-end spawns engine |
| ENG-2 | BLOCKING | What are the endpoints and payloads? | `GET /status`, `POST /sync` → job id, `GET /jobs/{id}`, `POST /ask` → Answer, `GET /models`; X-1 objects as JSON. | (a) streaming answers over WebSocket or SSE; (b) only `/ask` and `/sync` |
| ENG-3 | BLOCKING | Who starts and stops the engine; one vault or several? | Started on demand by a front-end; one per user, one vault at a time; exits after 30 min idle. | (a) an OS-managed service that never exits; (b) one engine per vault |
| ENG-4 | BLOCKING | What happens when a question arrives during a sync? | One sync at a time; `ask` uses the last committed index and waits for the GPU if a batch holds it. | (a) reject `ask` during sync; (b) pause the sync to answer |
| ENG-5 | BLOCKING | Which module owns the sync sequence and the ask loop? | `archivist.engine`: `sync(root) -> SyncReport`, `ask(question, root) -> Answer`; used by CLI and API. | (a) the CLI orchestrates; (b) separate `archivist.sync` and `archivist.ask` modules |
| ENG-6 | MINOR | Which HTTP library serves the API? | FastAPI + uvicorn (MIT/BSD) when the API is built. | (a) stdlib `http.server`, no dependency |

## SPEC contradictions

| # | Contradiction | Resolved by |
| --- | --- | --- |
| 1 | D8 vs D9: plain notes have no companion, so where do their wikilinks go? | WRT-5 |
| 2 | D24 "links only to generated pages" vs D19/D20/D24 links reaching user notes. | WRT-3, WRT-4 |
| 3 | D15 do-not-edit warning on all generated files vs D25 user-editable _aliases.md. | WRT-11 |
| 4 | D15 manifest holds only generated files, yet scan must report user-file changes. | SCAN-2 |
| 5 | D41 one model at a time vs ask needing embedding, reranker and answer; one-shot CLI. | CAT-13, CLI-3 |
| 6 | D34 avoids PyTorch vs txtai requiring torch and transformers. | IDX-7 (DECIDED: full txtai) |
| 7 | pyproject `>=3.9` vs txtai `>=3.11`. | X-2 (DECIDED: `>=3.11`) |
| 8 | D6 "no connection needed" vs getting model files onto the machine. | CAT-9 |
| 9 | Sequence step 5 append-only Mentions vs cleanup of stale and orphaned content. | WRT-12 |
| 10 | D38/D40 detail and closest note vs D48 Answer fields lacking both. | ANS-3, ANS-4 |
| 11 | "Draft Answer" status undefined; D48 has only verified, partial, not found. | ANS-2 |
| 12 | Image/scan contract has no page markers vs D38 exact-page citations. | IMG-3 |
| 13 | Folder summaries and status lines need a model; no module owns that call. | ENT-6, WRT-7 |
| 14 | D11 "source hash" undefined for multi-source files (entity, summary, aliases). | X-3 |
| 15 | D23 implies entity pages in many directories, but no placement rule exists. | WRT-1, ENT-5 |
| 16 | D13 answer model extracts vs D37 smaller extraction model allowed (wording). | CAT-11 |
| 17 | D41 "fit in 4 GB VRAM" vs D5 answer model 4–6 GB (wording). | CAT-5 |
| 18 | D27 txtai llama.cpp path may lack vision and reranking (unverified risk). | IMG-1, SRCH-3 |
