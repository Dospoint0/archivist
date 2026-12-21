# Engine and CLI

SPEC D8, D12, D22, D26, D33, D38–D41, D57–D61, D68–D71, D73–D77, D101–D102; S-10, S-19–S-26, S-30. Modules `archivist.engine` and `archivist.cli`. In-process API for v1; local HTTP service deferred with the Obsidian frontend (S-22). Dependency assembly can be injected; no heavy load on imports or page/help/status inspection.

```python
class SyncIssue(BaseModel):
    path: str
    step: str
    message: str

class SyncReport(BaseModel):
    created: tuple[str, ...]
    updated: tuple[str, ...]
    deleted: tuple[str, ...]
    repaired: tuple[str, ...]
    errors: tuple[SyncIssue, ...]

class VaultStatus(BaseModel):
    scan: ScanResult
    underscore_names: tuple[str, ...]
    pending_aliases: tuple[str, ...]

class Engine:
    def status(self, root: Path) -> VaultStatus: ...
    def sync(self, root: Path, *, include_hidden: bool | None = None) -> SyncReport: ...
    def ask(self, root: Path, question: str) -> Answer: ...
    def close(self) -> None: ...
```

- P-97: Scan read-only first; shell commands use status for staleness. Read existing config and app-owned manifest without following links. Defaults to hidden files excluded; set via sync flag `--include-hidden/--exclude-hidden` stored in `.archivist/settings.json` only after explicit request, refusing unsafe targets; no status/ask writes in vault. Program stages use explicit root/data/state overrides in tests, all under repo fixtures. Status reports underscore user files and post-edit pending aliases without model loading. First status/sync prints underscore warning when needed.
- P-98: Sync is one writer per vault; snapshot the source hashes processed. Sequence: apply prior corrections, convert audio, images, mixed/scanned PDF and PDF text as applicable (PDF text pass precedes vision for its page routing), extract changed notes and converter companions, summarize changed entities/folders including ancestors, write generated files with manifest and safe cleanup, update persisted index, only then commit source-state `{path: processed_hash}`. Report per-item failures without claiming their hashes synced. Retain prior facts and indexed versions for failed conversions rather than replacing with empty guesses. Remove state only after deletion reaches downstream stores. No real notes or external data touched on developer runs; override app-data in tests. Never quietly claim sync succeeded when runtime/evidence is unavailable.
- P-99: Ask reads the last published index (stale warning comes from CLI), search once, select checked excerpts by default or draft and verify quote location/evidence. No passages → not found with no draft completion. If the first draft has rejected claims or no claims despite evidence, retry once with rejected claims (or no-claim retry metadata); return verified claims from the second attempt only. Normal runtime/model errors propagate; invalid structured responses produce empty draft and enter retry. D77: use per-claim semantic callback only for enabled profile; otherwise use deterministic extractive check requiring raw trimmed claim text equal raw trimmed quote and the exact quote in the raw selected chunk. Verify each claim only against the passage aligned with it in `DraftAttempt.evidence` (P-121), preserving per-claim outcomes for retry and final rendering. A canonical not-found text is displayed by CLI, not a model claim. REPL reuses the ask group with sequential GPU reviewers under D76; sync does not run during active inference. All closes happen on success/failure.

## CLI

`archivist status [ROOT]`, `sync [ROOT]`, `ask [ROOT] QUESTION`, `chat [ROOT]`, `probe [--force]`; one positional to `ask` is the question for last-used root, two are explicit root/question (quote multiword shell questions). No stored root reports a usage error until root supplied. Last scope stored in app-data; `probe` needs no vault and reports proven model evidence or distinct hardware/configuration failure. The first setup that has a confirmed artifact plan may offer exact model acquisition; setup downloads never surprise an offline query without opt-in. `--yes` applies only to a displayed plan. Use stderr for stale notices, faults and progress, as in S-24. `--json` for ask serializes Answer with no human output on stdout; text shows first cited claim as summary and detail lines with exact heading/page/time path, marks partial status and gives nearest note on absence. Exit 0 for any successful answer or sync; exit 1 for runtime or sync errors, 2 for usage and 3 for `status` with a stale index. `chat` exits on EOF or `:quit`. Typer help and version behavior remain supported.

## Public API and test seams

Written by the engine implementer; describes what `archivist.engine` and `archivist.cli` do now. Importing either module loads no model, txtai, llama.cpp or CUDA library.

### Engine construction

```python
Engine(components: Components | Callable[[], Components] | None = None, *,
       data_dir: Path | None = None, now: Callable[[], datetime] | None = None)
```

- `components`: an instance, or a zero-argument factory called lazily the first time a sync step or an ask needs a model (never by `status`, never for a sync with nothing to do). `None` means `default_components`, the real wiring (below).
- `data_dir`: app-data root (D22); default `platformdirs.user_data_dir("archivist")`. Per vault the engine uses `<data_dir>/vaults/<sha256 of str(resolved root)>/` (same digest as `scan.default_state_path`): `state.json` (scan state, P-11), `facts.json` (FactStore), `index/` (VaultIndex data dir), `indexed.json` (engine record `{file: sha256 of the IndexDocument JSON}` of what the index holds) and `sync.lock`. Tests pass a `tmp_path` directory; nothing else outside the notes folder is written.
- `now`: clock for the `generated` header of written files (default: current UTC time).
- Other public names: `Engine.vault_dir(root)`, `Engine.state_path(root)`, `Engine.has_synced(root)` (state file exists; the CLI uses it for the first-sync underscore warning), `read_settings(root)` / `write_settings(root, include_hidden)`, `extractive_check(claim, chunk)` and `NOT_FOUND_TEXT`.
- Errors: per-item failures are `ArchivistError`, `OSError` or `ValueError` raised by a converter, extraction, summarizer, writer or index step; they become `SyncIssue`s. Anything else (including `archivist.runtime.ModelRuntimeError` and failures entering a model context) propagates out of `sync`/`ask` after the manifest and fact store are saved; nothing is committed.
- `Engine.close()` closes a cached index and the components (`components.models.close()`); idempotent. `status` never builds components.

### Components (the one injection point)

```python
@dataclass(frozen=True, kw_only=True)
class Components:
    models: ModelSet                                   # all model access
    open_index: Callable[[Path, EmbeddingProfile], IndexStore] = <lazy archivist.index.open_index>
    scan_dpi: int                                      # render DPI for scanned PDF pages (D67 benchmark)
    index_marker: Callable[[Path], str | None] | None = None
    rebuild_index: IndexRebuilder | None = None         # complete atomic snapshot, expected_marker kwarg
    index_cache_dir: Path | None = None                 # with the default txtai index: initialize_index_runtime(dir) before first index use

@dataclass(frozen=True)
class AskModels:                                       # the resident ask group (D70, D76)
    embedding: EmbeddingProfile                        # archivist.index protocol
    ranker: Ranker                                     # archivist.search protocol
    answer: AnswerModel | None                         # required when select is absent
    support_check: Callable[[Claim, str], bool] | None = None   # only for a D77-qualified group
    select: Callable[[str, tuple[str, ...]], int] | None = None

class ModelSet(Protocol):                              # fakes implement this
    def model_id(self, role: str) -> str               # profile/model id, no load (writers' `model` field)
    def speech(self) -> ContextManager[SpeechModel]          # convert.audio protocol
    def vision(self) -> ContextManager[VisionModel]          # convert.image protocol
    def extraction(self) -> ContextManager[ExtractionModel]
    def summarizer(self) -> ContextManager[SummaryModel]
    def embedding(self) -> ContextManager[EmbeddingProfile]  # indexing during sync
    def ask(self) -> ContextManager[AskModels]
    def close(self) -> None

class IndexStore(Protocol):                            # VaultIndex surface the engine uses
    update(changed, deleted); hybrid(question, *, limit); neighbors(files); chunks_for(files); close()
```

The built-in txtai seam supplies both marker and atomic rebuild functions. A marker identifies exactly which generation the Engine cached and verifies the index/document sidecar pair. Rebuild compares the previously observed marker under the writer lock and leaves the old generation readable on failure. Custom indexes may omit these functions; Engine will not wipe an unknown or incompatible store to emulate atomic rebuild.

Each context is one D41 batch: the engine enters `speech`, `vision`, `extraction`, `summarizer`, `embedding` one at a time, in that order, and only when that batch has work. A fake `ModelSet` can record the order of borrows, and fake models return canned JSON / vectors / scores, so full sync and ask flows run without models. `open_index` may be the real txtai `open_index` with a fake embedding profile, or a fake store.

`default_components(data_dir)` lazily delegates to `archivist.model_assembly.default_components`: probe hardware, select the fixed preset or a complete ranked workload, validate bound profiles/builds and verified local artifacts, then create `RuntimeModelSet` with the selected adapters. No automatic downloads, no partial role readiness. The shipped preset binds a fixed catalog and runtime builds independently of the ranking table. Explicit `archivist setup [--yes]` needs no vault. It displays exactly the paths, URLs, sizes and hashes in the installation plan, requires a TTY confirmation or explicit `--yes` for transfer, and only verifies the `ARCHIVIST_MODELS_DIR` override. Status, sync, ask and chat never silently trigger that transfer.

### Engine behaviour notes

- `status(root)`: read-only scan with the stored hidden-file setting; `underscore_names` = user source files whose base name starts with `_` (D60, S-10); `pending_aliases` = D101 proposals from a pure writer plan over the stored facts, each `"<_aliases.md path>: <entity>: <alias>"`.
- `sync(root, include_hidden=None)`: `None` uses `<root>/.archivist/settings.json` (`{"version": 1, "include_hidden": bool}`, default false); `True`/`False` is written there first (refused with `ArchivistError` if `.archivist` or the file is a symlink or not a regular folder/file). Steps: scan → drop facts of deleted sources → audio batch → PDF text pass → vision batch (images, then scanned PDF pages) → converter companions written via `generated.write_generated` → extraction of changed text notes and fresh converter companions → summarizer (changed/new entities; changed folders and ancestors, deepest first) → `writers.plan`/`writers.write` → manifest and fact store saved → index update with only the documents whose content changed (rebuilds after `IndexCompatibilityError`) → `commit_state` with `{path: hash processed}` for sources whose every step succeeded, plus deleted paths once the index update succeeded. In-process lock per engine plus a non-blocking `flock` on `sync.lock` (another sync of the same vault raises `ArchivistError`).
- `SyncReport`: `created`/`updated`/`deleted` = new / changed / deleted **sources** whose processing reached every store and whose state was committed; `repaired` = missing generated files (D59) written again, plus files whose D58 structure Writers rebuilt (S-8); `errors` = per-item `SyncIssue` with `step` one of `scan`, `read`, `convert`, `extract`, `summarize`, `write`, `index`. A source with an issue is never committed, so the next scan still shows it.
- `ask(root, question)`: blank question or no index yet → `not_found` without loading models. Otherwise search once. When `select` is present, follow the [excerpt contract](../research/no-switch.md#runtime-contract). Pass one question line and all retrieved texts to the selector. Zero declines and positive IDs are one-based. Without a selector use `answer.draft_attempt(..., extractive=support_check is None)`, claim *i* checked with `verify.check_claim(claim, [evidence[i]], support_check=...)` where the D77-off callback is the extractive check (raw trimmed claim text == raw trimmed quote, and that quote in the raw chunk). Any failed claim, or no claims, → exactly one retry with the failed claims; then only the second attempt's passing claims count. Result: all pass → `verified`; some → `partial`; none → `not_found` with search's `closest_note`. The opened index is cached per root and reused by follow-up asks (chat) until `sync` or `close`.

### CLI seams

`archivist.cli.app` (Typer). Tests monkeypatch `archivist.cli.app_data_dir` (returns the app-data root; last used root kept in `<app_data>/last_root.json`) and `archivist.cli.make_engine` (returns an `Engine`, closed by the CLI after each command). `probe` calls `archivist.catalog.probe_hardware`, `load_catalog` and `select_models`. Global `--version` prints `archivist <version>`. Exit codes: 0 success (any answer, a sync with no errors, an up-to-date status, a probe with a selection), 1 runtime/sync errors or a probe without a usable selection, 2 usage, 3 `status` with a stale index. Not-found text: `Not found in your notes.` followed by `Closest note: <path>` when known.

## D58 corrections in sync

After the scan and before any conversion, `sync` calls `writers.read_corrections` once and passes the same object to `resolve_entities`, `plan` and `write`. Unresolved correction problems are reported as `write` issues with the Writers message (the file is kept). Extraction of each note or converter companion receives `exclusions(file)`. When a media source changes in the same sync as a user edit of its companion, the converter does not write the companion; it hands the new conversion to `plan(converted=...)`, extraction reads the rendered text, and Writers publishes it only at the accepted edit's exact hash.
