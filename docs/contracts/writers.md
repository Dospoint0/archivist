# Writers and generated-file corrections

SPEC D7–D9, D11, D14–D15, D19–D25, D30, D54–D60, D68–D69, D94–D103; S-3, S-7–S-11. Modules `archivist.writers` and internal `archivist.corrections`. Model-free. Use generated.md for writes, scan.md Manifest for ownership, types.md for facts and locations, PyYAML safe loading for generated files only, stdlib/pydantic otherwise. Start with pure planning/rendering; persist correction-aware plans through generated helpers in the integration slice.

```python
class RenderedFile(BaseModel):
    identity: str   # stable logical ID, independent of collision suffix and current parent
    requested_path: str
    kind: ManifestKind
    title: str
    body: str
    model: str
    sources: tuple[str, ...]
    source_hash: str | None = None
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()

class Correction(BaseModel):
    section: str
    removed: tuple[str, ...] = ()  # stable keys of suppressed items, not old rendered bytes
    replacement: str | None = None  # user text to preserve until source fingerprint changes (S-8)
    source_fingerprint: str | None = None

class WriterPlan(BaseModel):
    files: tuple[RenderedFile, ...]
    stale_owned_paths: tuple[str, ...]
    pending_aliases: tuple[str, ...]
```

- P-122: Each kind has one stable logical ID: companion by original path, entity by saved canonical identity, folder/aliases by folder path. Choose all physical paths before rendering wikilinks via D60 ladder and manifest ownership (never treat a same-kind collision with another logical identity as owned). Match entity pages by saved logical ID; folder change moves the page using create-new and delete-old only if old bytes still match ownership after corrections are recorded. Detect case/NFC lookalikes consistently with generated.md, never write through symlink/junctions. Pure plan takes snapshots, actual writes revalidate ownership and adjust links if a collision occurs. Never remove a path just because its frontmatter looks generated.
- P-123: Merge NFC casefold names vault-wide; user alias entries outrank extracted aliases, deleted/excluded associations are removed before merges. Maintain a map from every original cited entity to effective entity identity. Mention order ascending date then natural path sort then source position (dedup exact repeated facts, prefer factual mentions over bare mentions within note). Logical page's folder is the lowest common ancestor of mentioning source parents. Sanitize names per D103, trim dots/spaces, use a stable fallback name if emptied; exact physical file name always comes from the allocator. Entity link uses actual vault-relative target (no `.md` required on app entity links), `[[path|display]]`. Source wikilinks retain source file name and valid heading/page/time anchor. Link `Your note: …` from casefolded stem matches against entity/aliases, sorted.
- P-124: Entity body format: `**Status:** <line>` (omit when empty), `Your note: <links>` if matches, then `## Mentions` and dated bullet lines, blank lines between blocks. Bare mention displays `mentioned`; location and source may be user file. Folder summary body contains the summarizer output, then `## Contents` and a deterministic sorted wikilink list for notes and subfolders (subfolder link to its summary). Foldername primary, `_foldername` fallback continuing underscores (D14/D60); root basename used. Alias body `# Aliases` title plus sorted `- Name: alias, alias` entries; omit commas for empty list and skip rows without aliases. D100 uses comment `<!-- You may edit this file to correct aliases. -->` in place of regular generated warning. Companion body adds `## Entities` plus one sorted resolved entity link per line; text notes get link-only companions even with no extracted entities, conversion bodies are preserved.
- P-125: Existing D58 edited generated pages are read as untrusted text, never as commands. Attach to each logical manifest entry the baseline normalized sections (or stable item keys and cached source fingerprint), active corrections, and the exact file hash last seen; store in versioned manifest with backwards-compatible defaults for v1. Compare user changes against baseline, not previous model output guesses. Removed mentions/aliases become stable suppression rules passed to extraction, independent of regeneration; retain explicit replacement content for same source fingerprint, then regenerate and reapply removals on source change (S-8). Rebuild required frontmatter/section markers from trusted data but keep recoverable user text, report every repair. An edited `_aliases.md` is authoritative and immutable by app, and contributes pending alias proposals to status (D101). If structure/correction cannot be recovered without possible data loss, leave the file and report the problem. Save manifest only for files successfully handled; do not claim applied corrections or delete modified descendants if publish failed.
- P-126: Fact store in per-vault app-data, keyed by source path; replace successful extractions atomically, drop deleted-source facts, preserve last successful extraction on failure. Rebuild pages from effective full facts and drop owned pages with no remaining mentions only after safe corrections reconciliation. Keep pure plan tests independent of persistence, then test collision skips, edited/missing/orphaned outputs and byte-identical user files under repo-scoped fixtures.

## Phase 1 public API

Phase 1 = generation without D58 correction re-application (P-125 comes in phase 2). Written by the Writers implementer; describes exactly what `archivist.writers` and `archivist.facts` do now. All typed objects are pydantic models per common.md (strict, frozen, extra forbidden, tuples). Paths follow P-3.

### Flow (engine or test)

```python
from archivist.facts import FactStore
from archivist.scan import Manifest
from archivist import writers

manifest = Manifest.load(root)
store = FactStore.load(path)                 # tests: a path under tmp_path; engine: FactStore.default_path(root)
store.put(extraction_result)                 # per successfully extracted note/companion (P-126)
snap = writers.snapshot(root, manifest)      # reads only
p = writers.plan(snap, store.results(), model="m", state=store.writer_state,
                 statuses={...}, summaries=[...])          # pure, no I/O
report = writers.write(root, manifest, p, store=store, now=datetime(...))
manifest.save(); store.save()                # the caller saves both (P-39)
```

### archivist.facts (app-data fact store, P-126)

```python
class AliasRow(BaseModel):        name: str; aliases: tuple[str, ...]
class SavedEntity(BaseModel):     identity: str; name: str; path: str; status: str = ""
class SavedFolder(BaseModel):     folder: str; summary: str; model: str
class SavedAliases(BaseModel):    path: str; rows: tuple[AliasRow, ...]   # rows the app last wrote (baseline)
class WriterState(BaseModel):     entities: tuple[SavedEntity, ...] = (); folders: tuple[SavedFolder, ...] = (); aliases: tuple[SavedAliases, ...] = ()

class FactStore:
    @staticmethod
    def default_path(root) -> pathlib.Path        # <platformdirs user_data_dir("archivist")>/vaults/<sha256 of resolved root>/facts.json
    @classmethod
    def load(cls, path) -> FactStore              # missing file -> empty store; corrupt/unknown version -> StateError
    path: pathlib.Path
    def put(self, result: ExtractionResult) -> None   # replaces everything stored for result.file
    def get(self, file: str) -> ExtractionResult | None
    def drop(self, file: str) -> None             # deleted source (D102); no error if absent
    def retain(self, files: Iterable[str]) -> None    # drop every stored file not in `files`
    def results(self) -> tuple[ExtractionResult, ...] # sorted by file
    writer_state: WriterState                     # read/write attribute
    def save(self) -> None                        # atomic JSON write; creates parent folders
```
A failed extraction simply isn't `put`, so the last successful one is kept. The store never writes inside the notes folder unless given such a path.

### archivist.writers

```python
class CompanionInfo(BaseModel):     # an unedited converter companion found on disk
    path: str; source: str; source_hash: str; model: str
    body: str                       # converted body (after title), without a trailing writer `## Entities` section
    title: str                      # converter title
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()  # header fields such as language
class AliasesFile(BaseModel):       # an _aliases.md the user edited (hash != manifest), parsed rows
    path: str; rows: tuple[AliasRow, ...]
class VaultSnapshot(BaseModel):
    root_name: str                  # basename of the notes folder (S-9)
    sources: tuple[str, ...]        # user source files (scan.md rules: P-8 extensions, hidden, .archivist, symlinks, generated excluded)
    text_hashes: tuple[tuple[str, str], ...]   # (text note path, sha256) for .md/.markdown/.txt sources
    folders: tuple[str, ...]        # every visited folder incl. root "" (hidden ones only with include_hidden)
    taken: tuple[str, ...]          # every existing path below root (files, folders, symlinks), for D60
    manifest: tuple[ManifestEntry, ...]
    edited: tuple[str, ...]         # manifest paths on disk whose hash differs from the manifest
    missing: tuple[str, ...]        # manifest paths not on disk
    companions: tuple[CompanionInfo, ...]
    user_aliases: tuple[AliasesFile, ...]
    physical_paths: tuple[tuple[str, str], ...]  # differing logical-to-physical spellings
    root_binding: tuple[str, int, int] | None   # resolved root, device, inode

class FolderSummary(BaseModel):     folder: str; text: str; model: str        # Summarizer output (D71, D99)
class ResolvedEntity(BaseModel):
    identity: str                   # "entity:<NFC casefold key>", stable (saved in WriterState)
    name: str; type: str; aliases: tuple[str, ...]
    facts: tuple[Fact, ...]         # D96 order, deduplicated, Fact.entity rewritten to `name`
    folder: str                     # D95 lowest common folder
class RenderedFile(BaseModel):
    identity: str                   # "companion:<source>", "entity:<key>", "folder:<folder>", "aliases:<folder>"
    requested_path: str             # physical path chosen by the plan's D60 allocator
    kind: ManifestKind; title: str; body: str; model: str
    sources: tuple[str, ...]; source_hash: str | None = None
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    links: tuple[str, ...] = ()     # identities of generated pages this body links to
    contributors: tuple[str, ...] = ()  # original sources for entity write errors
    previous_entities: tuple[SavedEntity, ...] = ()  # including absorbed merge members
    link_section_at: int = 0       # start of writer-authored link section within body
class PendingAlias(BaseModel):      file: str; entity: str; alias: str        # D101
class WriterPlan(BaseModel):
    files: tuple[RenderedFile, ...] # write order: aliases, entity, folder_summary (deepest first), companion
    stale_owned_paths: tuple[str, ...]  # manifest paths to remove (sorted)
    pending_aliases: tuple[PendingAlias, ...]
    kept_edited: tuple[str, ...]    # = snapshot.edited: user-edited generated files, never rewritten/removed in phase 1
    state: WriterState              # state to persist (planned paths)
    previous: WriterState          # pre-plan identity state, used when revalidating writes
    manifest: tuple[ManifestEntry, ...]  # ownership expected at publication
    physical_paths: tuple[tuple[str, str], ...]
    root_binding: tuple[str, int, int] | None
class WriteProblem(BaseModel):      path: str; message: str; sources: tuple[str, ...] = ()
class WriteReport(BaseModel):
    written: tuple[str, ...]        # actual paths written or already up to date
    removed: tuple[str, ...]
    kept_edited: tuple[str, ...]    # plan.kept_edited + files found edited at write/remove time
    pending_aliases: tuple[PendingAlias, ...]
    errors: tuple[WriteProblem, ...]
    state: WriterState              # with actual paths

def snapshot(root, manifest: Manifest, *, include_hidden: bool = False) -> VaultSnapshot   # reads only
def resolve_entities(snapshot, results, *, state: WriterState = WriterState()) -> tuple[ResolvedEntity, ...]  # pure
def plan(snapshot, results, *, model: str, state: WriterState = WriterState(),
         statuses: Mapping[str, str] = {}, summaries: Sequence[FolderSummary] = ()) -> WriterPlan       # pure
def write(root, manifest, plan, *, store: FactStore | None = None, now: datetime | None = None) -> WriteReport
def entity_file_name(name: str) -> str      # D103: "_" + sanitized name + ".md"
```

### Rules implemented
- **Live facts.** Only results whose `file` is a current source or a manifest companion whose source exists are used (D102).
- **Merging (D91, P-123).** Names and aliases merge by NFC casefold. Edited `_aliases.md` rows are unioned first. A (name, alias) pair present in the saved baseline of that edited file but absent from the user's row there is suppressed: extraction can't re-join those two (deleting un-merges, moving reassigns, D100). Display name: user row name, else saved name, else the extracted name with the earliest mention. Identity: a saved identity found among the component's keys (smallest if several), else `entity:` + key of the display name. `statuses` and the entity's `status` are keyed by identity; a missing status keeps the saved one (S-6).
- **Entity page (D95, D96, D98, P-124).** Path `<lowest common folder>/_<name>.md` via D103 (`\ / : * ? " < > | # ^ [ ]` and control characters → `-`, trimmed of spaces/dots, max 100 characters, empty → `entity-<8 hex>`). Header `aliases:` list only when non-empty. Body: `**Status:** …` (omitted when empty), `Your note: [[path|display]], …` (sources whose stem casefold equals the name or an alias, sorted by path in plain Python string order, P-3), `## Mentions`, then `- YYYY-MM-DD — text — [[file#anchor|display › anchor]]` lines; bare mentions show `mentioned`. Order: date, natural path sort, position; exact duplicates dropped; bare mentions dropped from a note that has a fact for the entity. Anchors: exact heading text, `Page N`, `HH:MM:SS`. Display of a file: name without a final `.md` (`session3`, `x.m4a`, `notes.txt`); unsafe display punctuation is cleaned. If literal target or heading syntax cannot be represented by a wikilink, use a relative Markdown link with a percent-encoded target/fragment, retaining exact characters in the destination.
- **Generated links (D24, P-123).** `[[<vault path without .md>|<display>]]`, e.g. `[[Campaign/_Grimble|Grimble]]`.
- **Folder summary (D7, D14, D99, S-9).** Every folder in `snapshot.folders`; path `<folder>/<foldername>.md` (root: `<root_name>.md`), D60 ladder. Title = folder name (root: root_name). Body: summary text (given, else saved, else empty), blank line, `## Contents`, blank line, one `- [[…]]` per source in the folder and per subfolder (link to its summary), sorted naturally by display then path. Manifest sources `(folder,)`.
- **_aliases.md (D23, D30, D100, D101).** One per folder holding entity pages. Its dedicated `<!-- You may edit this file to correct aliases. -->` comment appears immediately after the header, in place of (not alongside) the standard D58 warning. The title `Aliases` precedes sorted `- Name: alias, alias` rows; omit rows without aliases. An edited file is never rewritten or removed; aliases of entities in that folder that the user's rows don't list are reported as `PendingAlias`. Manifest sources `(folder,)`.
- **Companions (D68, S-7).** Every `.md/.markdown/.txt` source gets `<note>.md` (kind companion, sources `(note,)`, `source_hash` of the note, title = note file name). Body: `## Entities`, blank line, one `- [[entity link]]` per entity extracted from that note (sorted by display name), or empty when none. Converter companions keep header model/source_hash and converted body and get the same `## Entities` section appended when they have entities.
- **Allocation (D60, P-122).** Kind order aliases, folder_summary, entity, companion; identities keep their current path (saved entity path or manifest entry of the same kind and sources) when it is on the requested name's underscore ladder; otherwise an unclaimed manifest entry of the same kind on the ladder is adopted, else the first name not taken on disk (case/NFC-insensitive), in the manifest or by this plan. Only plan-owned entries are eligible for reuse, and names reserved by another identity or newly occupied by a non-file are skipped. Bind the plan to the original physical vault root and verify exact parent and file ownership before writing or removing anything. If the write lands elsewhere, adjust writer-authored links in later files; never rewrite matching text in a converter's body. Keep prior pages and saved state of all merge members after a failed publish.
- **Stale (D15, D102).** Manifest entries not produced by the plan, except converter companions whose source exists, are removed with `remove_generated` after all writes, unless edited (then kept and reported).
- **Edited files (phase 1).** Never overwritten or removed; `EditedFileError` at write time is reported in `kept_edited`, not raised. Other `ArchivistError`s per file go to `errors`; writing continues.

## Phase 2: correction reconciliation (D58, S-3, S-8)

Keep typed optional correction metadata on owned `ManifestEntry` records; v1 entries without it load unchanged. A record stores the trusted generated baseline (body or equivalent structured sections, with source fingerprints), exact last accepted file hash, persistent structural removals, explicit text replacements bound to their source fingerprint, and a sticky D101 user-managed alias flag. Strict unknown-field handling remains. Neither a header marker nor an edited basename alone grants ownership. Keep historical correction state attached to the logical writer identity during renames, and verify the exact old hash and new ownership before moving or publishing any state.

Expose a read-only `archivist.writers.read_corrections(root, manifest)` result with per-file accepted edits, structural-repair candidates, unresolved problems, and `exclusions(file) -> tuple[ExcludedAssociation, ...]`. The engine obtains this once before converters or extraction, then supplies it to reconciliation/publish; extraction uses the citable input path (a converter companion for media), not an unrelated source's correction. Stable deleted Mention identities are translated to source-scoped exclusions with the original trusted fact/entity and quote where identifiable. Deleted/reassigned aliases must not return through extraction, merged pages or alias discovery. Apply rules to existing stored facts for unchanged sources as well as future extractions. Unrelated files and facts must not be suppressed. Parse only exact baseline keys and typed fields; do not infer intent from a broken delimiter or treat edit text as code or instructions.

A benign user text replacement (including status, folder summary or transcription) stays verbatim while the relevant underlying source fingerprint is unchanged. When that source changes, regenerate the section and still apply stable removals. Required app-owned structure is rebuilt from trusted schema, retaining parseable user content, and every successful structural repair is returned in the sync report. Missing or broken baseline for an old edited record, ambiguous changes or races that cannot be safely classified leave the original untouched with an actionable issue; never guess lost intent or hide the block. Do not consider a correction processed before its file and manifest can be reconciled without losing it. Failed or partially published outputs must be retried on the next sync.

The user-managed alias flag stays set after acknowledging the accepted edited hash so ordinary scans can become clean without allowing the app to rewrite, rename, or delete that file (D101). The accepted rows govern merge/unmerge on future syncs; new aliases appear only on entity pages and in pending status output. A fresh edit still becomes dirty. Legacy edited alias entries continue to be recognized from their initial hash mismatch. All values are untrusted; no YAML code execution, file/path escapes, or writes to user sources.

Implemented API: `read_corrections(root, manifest, *, results=(), state=WriterState()) -> CorrectionRead` (read-only; `edits` are `CorrectionObservation`s, `issues` are `WriteProblem`s, plus `exclusions(file)`, `authorization(path)`, `replacement(path, section, fingerprint)`, `effective_results(results)`). `resolve_entities`, `plan` and `write` take the same `corrections=` object; `write` raises `ArchivistError` if it differs from the one used to plan, and only publishes an accepted edit whose live manifest entry and file hash still match the observation (otherwise every edit is reported and nothing is written). `plan(converted=...)` accepts converter companions produced under an accepted edit's authorization. `WriteReport.repairs` lists each `WriteRepair(path, sections)` that was rebuilt; `WriteReport.published` is False when a correction changed between reading and publishing, in which case nothing was written and the engine commits no source. A retired page keeps its removals and replacements as a manifest tombstone so they still apply if the identity returns; an accepted edit that only needed structural repairs has nothing to carry and is removed normally when its page retires. A replacement's source fingerprint uses the last trusted media hash of a blocked or unparsable companion, and keeps its prior binding when a contributing hash is unknown, so an unrelated blocked edit never discards it. An edited `_aliases.md` whose edit is unresolved still governs merges through its leniently parsed rows.

Phase-1 callers that do not opt into reconciliation preserve edits without applying them. Tests cover an initial unedited write, manual edit, restart, regeneration with unchanged and changed inputs, classification/repair and preservation of last good output after write failure, with all writes below repo fixtures.
