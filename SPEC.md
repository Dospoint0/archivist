# RAG Notes Assistant — Design Spec

Source of truth for every design decision. Owner decides; new decisions are added as the next D-number.

## Purpose and goals

A local assistant that answers questions about a folder of personal notes, built for high speed at low resource cost on mid-range machines. The user points it at a directory; it indexes everything in it and answers in plain language with references to the source notes.

**Goals**

- Answer factual questions from the notes, e.g. "What was the name of the NPC that gave the party the xyz quest?"
- Handle mixed sources: typed notes, voice recordings, PDFs, handwritten notes.
- Keep query-time cost low: heavy processing happens once, at setup and when files change.
- Find connections between notes automatically, so an answer can be assembled from facts spread across files.

**Non-goals** — none recorded yet.

**Target hardware** — mid-range machines are the target; low-end support is secondary. The first run detects the machine and chooses models to fit (D5).

## Decision log

| # | Decision | Rationale |
| --- | --- | --- |
| D1 | Filesystem-based: the user points the app at a notes directory; no import step or proprietary store for the notes themselves. | Notes stay portable and editable in any tool; low overhead. |
| D2 | Expensive conversion (speech-to-text, OCR, PDF extraction) runs once at setup and when files are added or changed, never at query time. Results are saved as text companion files. | Query latency and memory stay low; companions make every source indexable as plain text. |
| D3 | Small, specialized models per job (speech-to-text, OCR, embeddings/search) instead of one large general model. | Speed and low resource use. |
| D4 | A language model is used only for the final step: turning retrieved passages into a readable answer. | Keeps the one expensive model call per question, on a small input. |
| D5 | First run probes the system and picks a model per task, from the minimum viable model (e.g. Whisper tiny) up to the best that fits; each model is capped at 2 GB, except the answer model, which may use 4–6 GB where that measurably improves answers. | No fixed minimum spec; one-time ingest jobs can afford the strongest model the machine allows. |
| D6 | Everything runs locally, including the answer model. | Privacy; no account, key or connection needed. |
| D7 | Every folder gets a companion summary file. | Gives folder-level context for retrieval and for the user. |
| D8 | The app may create new files inside the notes folders but never edits existing user files. Companion files sit next to their originals. | The user's notes are never at risk; companions travel with the notes. |
| D9 | Connections are wikilinks written into companion files, generated at first run and whenever a file is added. | Readable, works with Obsidian-style tools, avoids symlink problems on Windows and sync services. |
| D10 | Supported inputs: Markdown and text, PDFs, images (typed and handwritten), audio. Scanned pages and handwriting go through a vision-language model, or a stronger model when the hardware allows. | Conversion is one-time, so quality is worth the cost. |
| D11 | Companion files are named after their source (session3.m4a → session3.m4a.md) and carry YAML frontmatter: source hash, model used, date produced. All output is Obsidian-compatible. | The hash detects stale companions; the model field allows re-processing with better models; the folder opens cleanly as an Obsidian vault. |
| D12 | Syncing is user-initiated. On launch the app scans for changes and tells the user when the index is out of date. | The user controls when heavy processing runs. |
| D13 | The answer model extracts entities (NPCs, quests, places, etc.) at ingest. Each entity gets its own page, and companions link to it with wikilinks. | Context-aware extraction; runs only at ingest. One page per entity gathers every mention. |
| D14 | Folder summaries are named foldername.md inside the folder (the folder-note convention); if that name is taken, _foldername.md. | Works with Obsidian folder-note plugins; the fallback never overwrites a user's note. |
| D15 | A manifest records every file the app creates and the hash of what it last wrote. Generated files carry a do-not-edit warning. The app may update or delete its own files. | Stale and orphaned files get cleaned up; user files are never touched. |
| D16 | Chunk size is set automatically to the largest the chosen embedding model handles safely, minus headroom for a contextual prefix. A model catalog (each model's task, size, input limit and requirements) drives both the hardware probe and the chunker. | One table of facts instead of model limits scattered through the code; chunks always fit the model. |
| D17 | Search combines keyword and semantic retrieval. When the answer model is capable enough, it also checks that the retrieved passages support the answer. | Keywords catch invented names; embeddings catch paraphrase; verification catches unsupported answers. |
| D18 | Existing open-source libraries and tools are used wherever one fits; custom code only fills gaps. Each implementation choice is confirmed with the owner. | Proven components cut build time and bugs. |
| D19 | Entity pages hold a status/summary line and a chronological Mentions section: one dated, sourced line per mention in any note. Retrieval also follows links to pull the original passages (graph expansion). | Facts from other notes reach the entity (e.g. a death in session 8); time order lets small models give the latest state. |
| D20 | Generated entity pages are named _Entity.md (e.g. _Grimble.md) by default, and link to the user's own note for that entity when one exists. | Never collides with a user-written note; one naming rule for every case. |
| D21 | Entities support aliases through Obsidian's aliases frontmatter field. | Obsidian compatibility; one entity found under all its names. |
| D22 | The index database lives in the OS app-data folder, not in the notes folder. | Keeps sync clean; companions hold the expensive work, so a rebuild on another machine only re-indexes text. |
| D23 | Each directory has a separate aliases file listing the aliases of the entities in it. The app copies those aliases into the aliases field of its own entity pages. | One readable place to review merges; Obsidian alias resolution still works through the generated pages. |
| D24 | Generated wikilinks only target files that carry the app's YAML header (its own generated pages), written as [[_Grimble\|Grimble]]. User notes are reached through a link on the generated page. | No ambiguity when a user note shares the entity's name; user notes are never required to change. |
| D25 | The aliases file is the one generated file the user may edit. When its hash no longer matches the manifest, the app reads the user's version as authoritative and never overwrites it. | The user confirms or undoes alias merges in one place. |
| D26 | A background engine exposes a local API; thin front-ends (Obsidian plugin and/or CLI) sit on top. | One engine, several interfaces; front-ends stay simple. |
| D27 | Models run in-process through txtai's llama.cpp support; no Ollama. whisper.cpp handles speech. | Same GGUF models and speed as Ollama without an extra service or an HTTP call per request. |
| D28 | Machine-learning code is written in Python; everything else in Rust. | Python has the ML ecosystem; Rust gives speed and a lean, reliable core. |
| D29 | txtai is the framework and its index is the store (keyword, vectors, graph). Where txtai lacks something Reor provides, Reor is used as a source. | txtai covers hybrid search, graph and pipelines in one Apache 2.0 dependency (D18). |
| D30 | The aliases file is named _aliases.md. | Matches the underscore convention for generated files. |
| D31 | The project is open source under AGPL-3.0. | Keeps all derivatives open; allows reusing Reor's AGPL code directly. |
| D32 | Rust is built as a Python extension (PyO3 with maturin): Python is the main program, Rust supplies fast modules (scanning, hashing, manifest, watching). | Simplest packaging; one process; the pattern used by Polars and pydantic-core. |
| D33 | The CLI is the first front-end; the Obsidian plugin follows. | Cheapest to build and easiest to test against. |
| D34 | As many models as possible run on the ggml/GGUF family: llama.cpp for the answer model, vision-language model, embeddings and reranker; whisper.cpp for speech. PyTorch is avoided where an equivalent exists. | Quantized, CPU-optimized, and a far smaller install than PyTorch; txtai supports llama.cpp for both its LLM pipeline and embeddings. |
| D35 | Reference machine (lower end of the target range): laptop with an RTX 3050 laptop GPU, a decent CPU and 8 GB of system RAM. | Common mid-range hardware; all speed and fit tests run against it. |
| D36 | Accuracy outranks speed. Among accurate options, choose the fastest configuration that keeps the active model fully in GPU memory. | Models split between GPU and system RAM run several times slower. |
| D37 | Entity extraction at ingest uses a smaller model than the answer model only if it extracts as accurately. | Faster first ingest without losing link quality. |
| D38 | Answers open with a one-sentence answer, then detail. Citations point to the exact heading, page or audio timestamp. When nothing is found, the app says so and offers the closest related note. Sourcing is strictly enforced: every claim needs a citation whose quote is verified against the source. | Fast to read; every fact checkable; unsupported claims never reach the user. |
| D39 | The evaluation set is one or two public-domain books split into chapters as test notes. An agent generates the questions late in the project. | Free, shareable test data with real characters, places and events. |
| D40 | When a claim fails source verification: retry once; then answer partially with only verified claims; if none survive, say not found and offer the closest related note. | Strict sourcing without discarding answers that are partly right. |
| D41 | Models load one at a time, and the loaded model stays resident until a different one is needed. Ingest runs in batches by model (all audio, then all images, then extraction). | Largest models fit in 4 GB of VRAM; follow-up questions skip reloading. |
| D42 | Test books: one famous, one obscure. Both are short public-domain books with short chapters and freely available audio versions. | Comparing the two exposes answers given from the model's memory; free audio gives transcription tests a known text. |
| D43 | Each stage in the system overview is its own module with its own tests. | Matches the black-box, per-module testing workflow. |
| D44 | Stages that produce files (converters, extraction, writers) use those files as their contract: given an input file, the expected output file. | Easy to test and inspect; the files already exist in the design. |
| D45 | Anything Rust would speed up is written in Rust. | Speed is a priority; model inference already runs in C/C++. |
| D46 | Scan and handwriting tests are skipped for now; a PDF without a text layer may be used where it helps. | Converter accuracy depends on the chosen model; the only remedy for failure is a better model. |
| D47 | In-memory stages (search, answer, verify) pass typed objects with declared fields; a missing or wrong field is an error. | Mistakes fail loudly instead of becoming wrong answers; tests can build exact inputs. |
| D48 | Passage fields: file; heading, page or timestamp; text; score. Answer fields: one-sentence summary; claims (text, quote, source); status (verified, partial, not found). | Enough to cite exactly and to verify every quote. |
| D49 | The full txtai package is used, including its required PyTorch and transformers dependencies. | Owner decision resolving the D29/D34 tension: txtai's standard install requires torch. |
| D50 | Minimum Python version is 3.11. | Required by current txtai (D29). |
| D51 | Typed objects (D47) are pydantic v2 models. | Owner-approved library (D18). |
| D52 | File hashing uses SHA-256 (Rust sha2 crate). The scan uses the Rust walkdir crate and serde + serde_json. | Owner-approved libraries (D18, D45). |
| D53 | The OS app-data folder (D22) is located with Python platformdirs. | Owner-approved library; one side decides the path, so Rust and Python never disagree. |
| D54 | The app is named Archivist. Its hidden folder inside the notes folder is .archivist/. | Owner decision. |
| D55 | The manifest lives at <notes>/.archivist/manifest.json (SCAN-1). | Travels with the notes. |
| D56 | A file counts as changed only when its content differs; touching it without an edit does not count (SCAN-4). How it is detected cheaply (e.g. size and mtime first, hash only when they differ) is an implementation choice. | Sync services rewrite mtimes; avoids needless reconversion. |
| D57 | Hidden files and folders are skipped by default; a user setting includes them. Links to other locations (symlinks) are never followed (SCAN-8). | Skips .obsidian, .git etc.; avoids loops and leaving the notes folder. |
| D58 | Users may edit generated files to correct them (SCAN-10). The header warning reads: "App-owned file. You may correct it; your corrections are kept, but the app may rewrite other parts." This replaces the do-not-edit warning of D11/D15. Edits are corrections: they are recorded in the manifest and reapplied whenever the file is regenerated (e.g. a removed wrong association, such as Grimble the place tagged as Grimble the NPC, never comes back), and entity extraction treats them as known corrections. If an edit breaks the file's structure (header, required sections), the app repairs the structure, keeps the user's content where possible, and reports each repair. | Users fix mistakes where they see them; fixes survive regeneration. |
| D59 | Deleted generated files are recreated on the next sync (SCAN-11). | The app owns these files. |
| D60 | Name collisions (X-8): a generated file is never skipped. Underscores are added until the name is free (_Grimble.md, then __Grimble.md), and the actual name is recorded in the manifest so links resolve to it. The first run and the docs warn users not to start their own file names with an underscore. | Every source gets its generated files; user files are never overwritten. |
| D61 | No testing on a real RTX 3050 (amends D35). Fit tests enforce a 4 GB VRAM budget, measured as actual GPU memory in use, on the development machine (RTX 4070 laptop, 8 GB). Speed tests only compare configurations against each other. GPU tests are parked until the NVIDIA driver works (Q-C). | Reference-class budget without reference hardware. |
| D62 | PDF text extraction uses PyMuPDF (Q-D). | Owner choice; AGPL-compatible. |
| D63 | Audio: pywhispercpp (whisper.cpp) and faster-whisper are benchmarked on test audio. The more accurate (word error rate) wins; at equal accuracy, the faster. This overrides D27/D34's ggml preference for audio (Q-D). | Accuracy first (D36). |
| D64 | The project is pinned to Python 3.12 (supersedes D50) and uses the official llama-cpp-python CUDA wheels (Q-D). | Official prebuilt CUDA wheels exist for 3.12. |
| D65 | The 2 GB per-model cap of D5 is a soft guideline, not a rule. What matters is that each active model fits fully in GPU memory (weights + vision part + working memory) within the budget (Q-F). | Fit, not file size, decides speed (D36). |
| D66 | A smaller model set for machines without a GPU is deferred to a later update and not built now (Q-F). | Focus on the target hardware. |
| D67 | The scan and handwriting model is chosen by benchmark: accuracy first, then speed. The answer model and dedicated vision or OCR models compete equally; using fewer models is not a goal (Q-F). | Accuracy first (D36). |
| D68 | Every user Markdown note gets a companion (note.md → note.md.md) that holds its links; the user's note is never edited (resolves D8 vs D9, WRT-5). | Links for plain notes without touching user files. |
| D69 | D24 applies only to links that name an entity. Citations and source links may point to user files (WRT-3, WRT-4). | Citations must reach the exact source. |
| D70 | While answering, the embedding model and reranker stay loaded alongside the answer model. One-model-at-a-time (D41) still applies during ingest (CAT-13). | Every question needs all three. |
| D71 | A Summarizer module makes the model call for folder summaries; Writers only write files (ENT-6, WRT-7). | One module per model call; Writers stay model-free. |
| D72 | Each task's model is chosen by benchmark on the development machine — accuracy first, then speed, and it must fit the 4 GB budget — from the licence-checked candidates in docs/research/models.md (Q-CAT-1, CAT-3). | Accuracy first (D36); licences checked (D31). |
| D73 | v1 supports NVIDIA GPUs (CUDA) only. AMD, Intel and Apple GPUs and machines without a GPU get a clear "not supported yet" message (Q-CAT-2, CAT-7). | Focus on the target hardware; see D66. |
| D74 | Hardware detection uses nvidia-ml-py (VRAM, driver) and psutil (RAM, CPU) (Q-CAT-3, CAT-8). | BSD-licensed, standard tools. |
| D75 | Model files are downloaded on first run, after the user confirms, from Hugging Face into the app-data models folder, and their hash is verified. `ARCHIVIST_MODELS_DIR` points to pre-downloaded files instead (Q-CAT-4, CAT-9). | D6: no connection needed after setup. |
| D76 | While answering, embedding, reranking and both extractive readers run on CPU. Intern-Decision-4B checks each selected passage on GPU. On reader disagreement only, unload Intern, use Qwen3.5 4B for shortlisting, then unload Qwen and restore Intern. Keep the 4,000,000,000-byte GPU cap. Ingest remains sequential with 2B extraction and summaries, 0.8B vision plus projector, and faster-whisper small. | Owner decision 2026-12-19. This fixed CLI preset takes precedence over earlier placement and ranking defaults including D36, D37, D63, D65, D70 and D72. |
| D77 | The model-based support check (D17) is enabled for an answer model only if it measurably improves sourcing accuracy on the evaluation set (Q-CAT-6, CAT-12). | "Capable enough" defined by measurement. |
| D78 | PDF companions mark pages with visible headings `## Page N` (physical, 1-based), linkable from citations (Q-PDF-1, PDF-2). | Exact-page citations (D38). |
| D79 | Mixed PDFs are decided per page: pages without a text layer go to the scan converter; one companion per PDF (Q-PDF-2, PDF-3). | One file per source (D11). |
| D80 | No size, page or time limits for PDFs for now (Q-PDF-3). | Revisit if a problem appears. |
| D81 | Audio is decoded with PyAV (bundled FFmpeg libraries), not a system ffmpeg (Q-AUD-1, AUD-2). | Nothing extra for the user to install. |
| D82 | Transcripts have one line per segment, `[HH:MM:SS] text` (Q-AUD-2, AUD-3). | Exact timestamp citations (D38). |
| D83 | Audio is transcribed in the spoken language (auto-detected), recorded as `language:` in the header; no translation (Q-AUD-3, AUD-4). | Faithful text for quote verification. |
| D84 | No absolute word-error-rate bar: the D63 benchmark winner is chosen, and later model changes must not regress (Q-AUD-4, AUD-5). | Relative acceptance (D36). |
| D85 | The test books are Alice's Adventures in Wonderland (famous) and The Gold of Fairnilee (obscure), with their LibriVox recordings (Q-AUD-5; fixes D39, D42). | Owner choice. |
| D86 | An image companion holds a verbatim Markdown transcription of the visible text; if there is no text, a `## Description` section with one short paragraph (Q-IMG-1, IMG-2). | Photos without text still become searchable. |
| D87 | HEIC images are not supported in v1 (Q-IMG-2, IMG-5). | No extra dependency. |
| D88 | Entity types are open: a free-text type; the prompt suggests person, place, organisation, item, event, quest, creature (Q-ENT-1, ENT-2). | Works for any kind of notes. |
| D89 | A fact's date: frontmatter `date`/`created`, else an ISO date in the file name, else the file's modification time; ties ordered by natural-sort path, then position in the note (Q-ENT-2, ENT-3). | Chronological Mentions (D19). |
| D90 | One Mention line per distinct extracted fact; a note that only names the entity gets one "mentioned" line (Q-ENT-3, ENT-4). | Every fact traceable to its source. |
| D91 | Entities are vault-wide, merged by case-insensitive name plus aliases (extracted and _aliases.md; the user's edits win). Same-name different things are not split automatically; the user splits them by correction (D58) (Q-ENT-4, ENT-5). | Simple, predictable merging. |
| D92 | The entity status line (D19) is written by the Summarizer module; Writers stay model-free (Q-ENT-5, ENT-6). | One module per model call (D71). |
| D93 | Extraction acceptance: real-model recall ≥ 80 % against a hand-labelled entity list from the test books, at temperature 0 (Q-ENT-6, ENT-9). | A measurable bar. |
| D94 | YAML frontmatter is parsed with PyYAML (Q-WRT-0). | Needed to repair structure and read corrections (D58). |
| D95 | An entity page sits in the lowest common folder of all notes that mention it, and moves up when mentions spread (Q-WRT-1, WRT-1). | Pages stay near their notes. |
| D96 | Entity page layout: header (+ aliases), warning, `# Name`, `**Status:** …`, `Your note: [[…]]` when one exists, `## Mentions` with `- YYYY-MM-DD — fact — [[source#heading]]` lines, oldest first (Q-WRT-2, WRT-2). | Latest state last (D19). |
| D97 | Links to user notes and sources are wikilinks with heading/page anchors, e.g. `[[session3.md#Tavern\|session3 › Tavern]]`; audio citations link to the companion's timestamp (Q-WRT-3, WRT-3). | Exact, clickable citations (D38, D69). |
| D98 | "Your own note" for an entity (D20) is any note whose file name equals the entity's name or an alias, case-insensitively; with several, all are linked (Q-WRT-4, WRT-4). | Predictable rule. |
| D99 | Folder summary layout: a 1–3 sentence summary (Summarizer), then a `## Contents` list linking the folder's notes and subfolders (Q-WRT-5, WRT-7). | Context for retrieval and the user (D7). |
| D100 | `_aliases.md` format: header, a "you may edit this file" comment, `# Aliases`, one line per entity `- Name: alias, alias`. Moving an alias reassigns it; deleting it un-merges (Q-WRT-6, WRT-9, WRT-11). | One readable place to review merges (D23, D25). |
| D101 | After the user edits `_aliases.md`, the app never rewrites it; newly found aliases appear only on entity pages, and `archivist status` lists them for the user to add (Q-WRT-7, WRT-10). | D25: the user's version is authoritative. |
| D102 | When a note changes or is deleted, its old Mention lines are removed (entity pages are rebuilt from a fact store in app-data); pages left with no mentions are deleted (Q-WRT-8, WRT-12). | No stale facts. |
| D103 | Entity file names replace characters illegal on Windows/Obsidian (`\ / : * ? " < > \| # ^ [ ]`) with `-`, max 100 characters; names differing only in case are one entity (Q-WRT-9, WRT-13). | Portable file names. |

## System overview

The app is a Python program built on txtai, with Rust extension modules for file-system work, driven first by a CLI and later by an Obsidian plugin (D26, D28, D29, D32, D33). It works in two phases: **sync**, which converts and indexes the notes, and **ask**, which answers questions.

- **Rust core** — folder scan, hashing, manifest, and the launch-time staleness check (D12, D15).
- **Model catalog and hardware probe** — one table of models and their limits; the first run picks a model per task that fits the GPU (D5, D16, D36).
- **Sync pipeline** — converters (whisper.cpp for audio, a vision-language model via llama.cpp for scans and handwriting, direct text extraction for PDFs with a text layer), entity extraction, and writers for companions, entity pages, folder summaries and _aliases.md (D10–D15, D19–D25).
- **Index** — txtai's keyword, vector and graph index, stored in the OS app-data folder (D17, D22).
- **Ask pipeline** — hybrid search, graph expansion, reranking, the answer model, then source verification (D17, D19, D38, D40).

All models run in-process on llama.cpp or whisper.cpp, one loaded at a time (D27, D34, D41).

```
SYNC:  Notes folder -> Scan & manifest (Rust) -> Convert (audio, scans, PDFs) -> Extract & write (entities, summaries) -> Index (txtai, app data)
                ^                                                                        |
                +-------------------- generated files written back next to sources -----+
ASK:   Question (CLI) -> Search (hybrid + graph links) -> Rerank & answer (GPU) -> Verify quotes -> Answer with sources
                                                              ^                       |
                                                              +-- retry once, then partial or not found
```

## Ingestion (sync)

Sync turns every source into Markdown the index can read, writes link files, and never modifies a user file (D2, D8).

| Source | Conversion | Output |
| --- | --- | --- |
| Markdown, text | None | Indexed as-is; entities extracted |
| PDF with a text layer | Direct text extraction (library to be chosen) | Companion with page markers |
| Scanned PDF, image, handwriting | Vision-language model via llama.cpp | Companion |
| Audio | whisper.cpp | Companion with timestamps |

**Generated files** — every one carries a YAML header (source hash, model, date), the app-owned-file warning of D58 (users may correct generated files; corrections are kept), and an entry in the manifest (D11, D15, D58):

- Companion: source name + .md, next to the source (session3.m4a.md). User Markdown notes get one too, holding their links (note.md.md, D68).
- Name collisions add underscores until the name is free; the manifest records the actual name (D60).
- Entity page: _Entity.md, with a status line and a chronological Mentions section; links to the user's own note for that entity if one exists (D19, D20).
- Folder summary: foldername.md, or _foldername.md if taken (D7, D14).
- _aliases.md per directory; the one generated file the user may edit (D23, D25, D30).

**Sequence**

1. On launch, the Rust core scans the folder and reports whether the index is stale (D12).
2. The user runs sync.
3. Conversion runs in batches by model: audio, then images and scans, then PDFs (D41).
4. The extraction model reads each new or changed text and returns entities and aliases (D13, D37).
5. Entity pages get new Mention lines appended; status lines are regenerated where facts changed (D19).
6. Folder summaries are regenerated for changed folders and their parents (D7).
7. Stale or orphaned generated files are updated or deleted via the manifest (D15).
8. The index is updated (D29).

## Indexing and retrieval

Retrieval combines keyword search, semantic search and the link graph, so both invented names and paraphrased questions find their passages (D17, D19).

**Chunking** — chunk size is the largest the selected embedding model handles safely, minus headroom for a contextual prefix (file name, folder, folder-summary line), read from the model catalog (D16).

**Index** — txtai holds the keyword index, the vectors and the link graph in one store in the OS app-data folder; embeddings run on llama.cpp (D22, D29, D34).

**Query steps**

1. Hybrid search: keyword and semantic results, fused (D17).
2. Graph expansion: add passages from notes linked to the entities found (D19).
3. Rerank the candidates with a small reranker on llama.cpp (D34).
4. Pass the top passages to the answer model (Answer generation).

## Default evidence answers

The [current preset](docs/research/no-switch.md) searches once, requires both CPU readers to propose evidence and uses Qwen to resolve disagreement and check the chosen passage. Return the original indexed excerpt with its source. Omit unsupported lines and mark a partial result when some lines survive. Decline when none survive. This supersedes draft and quote generation for default CLI queries. Complex prose remains a benchmark task.

## Answer generation for injected draft models

The answer model writes only from retrieved passages, and no claim reaches the user without a verified source (D4, D38).

**Model** — the largest answer model that fits fully in GPU memory, up to 4–6 GB on larger GPUs; about 3–3.5 GB on the 4 GB reference GPU. It runs in-process on llama.cpp and stays loaded between questions (D5, D35, D36, D41).

**Format** — a one-sentence answer, then detail. Each claim cites its source as a link to the exact heading, PDF page or audio timestamp, with a supporting quote (D38).

**Verification**

1. Each quote is string-matched against the cited passage.
2. When the model is capable enough, it also checks that the passages support the answer (D17).
3. On failure: retry once; then answer with only the verified claims, marked partial; if none survive, say not found and offer the closest related note (D40).

## Modules and contracts

Each stage in the overview is its own module with its own black-box tests (D43). File-producing modules are tested on files; in-memory modules on typed objects (D44, D47).

| Module | Language | Input | Output (contract) |
| --- | --- | --- | --- |
| Scan and manifest | Rust | Notes folder, manifest | List of new, changed, deleted and orphaned files; staleness flag |
| Model probe | Python + catalog | Hardware info, model catalog | Chosen model per task |
| Audio converter | Python (whisper.cpp or faster-whisper, D63) | Audio file | Companion .md with timestamps and YAML header |
| Image and scan converter | Python (llama.cpp VLM) | Image or scanned PDF | Companion .md with YAML header |
| PDF text converter | Python (PyMuPDF, D62) | PDF with text layer | Companion .md with page markers |
| Entity extraction | Python (llama.cpp) | Text of a note or companion | Entities, aliases and dated facts with sources |
| Summarizer | Python (llama.cpp) | A folder's contents | Folder summary text, passed to Writers (D71) |
| Writers | Rust where it speeds things up | Extraction output, folder summaries, manifest | Entity pages, folder summaries, _aliases.md, wikilinks; manifest updated |
| Index | Python (txtai) | Text files | Updated keyword, vector and graph index |
| Search | Python (txtai) | Question | Typed list of Passages |
| Answer | Python (llama.cpp) | Question, Passages | Typed draft Answer |
| Verify | Rust or Python | Draft Answer, Passages | Typed final Answer: verified, partial or not found |

Rust takes any part it would speed up (D45); model inference stays in llama.cpp and whisper.cpp.

**Typed objects** — confirmed fields (D48):

- Passage: file, heading or page or timestamp, text, score.
- Answer: one-sentence summary, claims (each with text, quote, source), status.

## Testing and acceptance

Accuracy is the first acceptance criterion; speed is judged second, on the reference machine (D35, D36).

- **Accuracy** — one or two public-domain books split into chapters serve as test notes; an agent generates questions with known answers and sources late in the project (D39). One book is famous and one obscure, to expose answers given from memory; both have free audio versions for transcription tests (D42). A model, prompt or setting change is accepted only if accuracy holds or improves.
- **Sourcing** — every answer's citations must pass quote verification; failures must follow the retry, partial, not-found path (D38, D40).
- **Fit and speed** — on the reference machine each active model must sit fully in GPU memory; among accurate configurations, the fastest wins. No fixed time targets are set (D36).
- **Safety of user files** — after any sync, every user file is byte-identical to before; only manifest-listed files may change (D8, D15).

## Open questions

None. New questions that come up during the build are added here and decided by the owner.
