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
- P-99: Ask reads the last published index (stale warning comes from CLI), search once, draft and verify quote location/evidence. No passages → not found with no draft completion. If the first draft has rejected claims or no claims despite evidence, retry once with rejected claims (or no-claim retry metadata); return verified claims from the second attempt only. Normal runtime/model errors propagate; invalid structured responses produce empty draft and enter retry. D77: use per-claim semantic callback only for enabled profile; otherwise use deterministic extractive check requiring raw trimmed claim text equal raw trimmed quote and the exact quote in the raw selected chunk. Verify each claim only against the passage aligned with it in `DraftAttempt.evidence` (P-121), preserving per-claim outcomes for retry and final rendering. A canonical not-found text is displayed by CLI, not a model claim. REPL reuses the whole resident ask group; sync does not run during active inference. All closes happen on success/failure.

## CLI

`archivist status [ROOT]`, `sync [ROOT]`, `ask [ROOT] QUESTION`, `chat [ROOT]`, `probe [--force]`; one positional to `ask` is the question for last-used root, two are explicit root/question (quote multiword shell questions). No stored root reports a usage error until root supplied. Last scope stored in app-data; `probe` needs no vault and reports proven model evidence or distinct hardware/configuration failure. The first setup that has a confirmed artifact plan may offer exact model acquisition; setup downloads never surprise an offline query without opt-in. `--yes` applies only to a displayed plan. Use stderr for stale notices, faults and progress, as in S-24. `--json` for ask serializes Answer with no human output on stdout; text shows first cited claim as summary and detail lines with exact heading/page/time path, marks partial status and gives nearest note on absence. Exit 0 for any successful answer or sync; exit 1 for runtime or sync errors, 2 for usage and 3 for `status` with a stale index. `chat` exits on EOF or `:quit`. Typer help and version behavior remain supported.
