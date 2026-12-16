# Generated-file helper — contract

Module: `archivist.generated` (Python; hashing may call `archivist.scan.hash_file`). Shared by converters, Summarizer output and Writers (P-7). Read docs/contracts/common.md and docs/contracts/scan.md (the `Manifest` / `ManifestEntry` API) first.
SPEC: D8, D11, D14, D15, D20, D54, D55, D58, D59, D60. Provisional items: P-34 to P-41 in PROGRESS.md.

## Functions

```python
WARNING = "<!-- App-owned file. You may correct it; your corrections are kept, but the app may rewrite other parts. -->"

def render_generated(*, kind: ManifestKind, title: str, body: str, model: str,
                     generated: datetime, source: str | None = None, source_hash: str | None = None,
                     extra: Mapping[str, str | tuple[str, ...]] = {},
                     comment: str = WARNING) -> str

def write_generated(root, manifest: Manifest, *, path: str, kind: ManifestKind, title: str, body: str,
                    model: str, sources: tuple[str, ...] = (), source_hash: str | None = None,
                    extra: Mapping[str, str | tuple[str, ...]] = {}, generated: datetime | None = None,
                    overwrite_edited: bool = False, comment: str = WARNING,
                    existing_parent: str | None = None,
                    owned_entries: tuple[ManifestEntry, ...] | None = None,
                    reserved_names: Collection[str] = (), root_identity: tuple[int, int] | None = None,
                    correction: CorrectionState | None = None,
                    accepted_edit: tuple[ManifestEntry, str] | None = None) -> str

def remove_generated(root, manifest: Manifest, path: str, *, existing_parent: str | None = None,
                     expected_entry: ManifestEntry | None = None,
                     root_identity: tuple[int, int] | None = None,
                     accepted_edit: tuple[ManifestEntry, str] | None = None) -> None
```

## render_generated (P-34)
Returns the exact file text of common.md's layout:
1. `---`
2. `archivist: <kind>`
3. `source: <source>` and `source_hash: <hash>`, only when given (companions)
4. `model: <model>`
5. each `extra` key in the given order: a string as `key: value`; a tuple as `key:` followed by one `  - item` line per item (`key: []` when empty)
6. `generated: <UTC, YYYY-MM-DDTHH:MM:SSZ>` (a naive datetime is taken as UTC; an aware one is converted)
7. `---`, then the supplied single-line HTML comment (`WARNING` by default), a blank line, `# <title>`, a blank line, then `body`. D100 aliases use the dedicated edit comment.
The result ends with exactly one `\n` (trailing newlines of `body` are normalised; an empty body gives the title line as the last line). LF only.

Scalar values are written plain when that is safe YAML, otherwise as a JSON-style double-quoted string (`json.dumps(value, ensure_ascii=False)`). A value must be quoted if it is empty, has leading or trailing whitespace, contains `: ` or ` #`, starts with any of `` -?:,[]{}#&*!|>'"%@` ``, contains a newline, or looks like a YAML bool/null/number (`true`, `no`, `null`, `~`, `1.5`, …, case-insensitive). The header must parse with a standard YAML parser to the same strings (P-35).

## write_generated
- **Validation.** `path` must be vault-relative per common.md and end in `.md`; otherwise `ArchivistError`. Nothing is ever written outside `root`.
- **Choosing the actual name (D60, P-36).** Candidates in order: `path`, then the same folder with one more leading `_` on the file name each time (`_x.md`, `__x.md`, …). Take the first candidate that is either (a) a manifest entry of the same `kind`, or (b) neither in the manifest nor present on disk. A candidate held by a user file (on disk, not in the manifest) or by a manifest entry of a different kind is skipped. Example: `path="notes/Grimble.md.md"` with a user file of that name → `notes/_Grimble.md.md`.
- **Edited files (D58, P-37).** If the chosen file exists and its hash differs from the manifest hash (the user corrected it), raise `EditedFileError` (subclass of `ArchivistError`, defined in `archivist/errors.py`) unless `overwrite_edited=True`. Reapplying corrections is the caller's job (Writers).
- **Missing files (D59).** A manifest entry whose file is absent is simply written again.
- **Writing (P-38).** Render with `render_generated` (`generated` defaults to now, UTC; `source` for `kind="companion"` is the file name of `sources[0]`). Create parent folders if needed. Atomic: temp file in the same folder, then rename. Then `manifest.record(ManifestEntry(path=<actual>, kind=kind, hash=<sha256 of the written bytes>, sources=sources))`. The caller calls `manifest.save()` (P-39).
- **Unchanged content (P-40).** If the file exists, isn't edited, and the new text equals the existing text apart from the `generated:` line, the file is not rewritten (so `generated` isn't bumped, X-4) and the manifest entry stays as it is.

## remove_generated (P-41)
Deletes the file at `path` if it exists and removes the manifest entry. If `path` is not in the manifest, raise `ArchivistError` and delete nothing (D8: user files are never touched).

## Clarifications, round 2 (P-35r, P-36r, P-40r, P-49 to P-52)
- **Quoting (P-35r).** Besides the listed triggers, quote a value that ends in `:`, contains a tab or control character, looks like any YAML 1.1/1.2 scalar that isn't a string (bools incl. `y`/`n`/`on`/`off`, null, ints incl. `0x1F`/`0o17`/`0b1`/`1_000`/`+1`, floats incl. `1e3`/`.inf`/`.nan`, sexagesimal `1:30`, dates and timestamps such as `2026-12-08`), or is `=` or `<<`. Characters YAML can't hold raw are written as `\uXXXX` escapes.
- **Stable collision names (P-36r).** Before taking any free candidate, search every manifest entry in the same folder named `x.md`, `_x.md`, `__x.md`, … for one of the same `kind` (for companions also the same `sources[0]`); if one exists, reuse the one with the fewest underscores, even if an earlier candidate has become free. Otherwise take the first candidate that is neither on disk nor in the manifest. A title containing a line break raises `ArchivistError`; any other title is written verbatim. A name, once assigned, never moves on its own.
- **Unchanged content (P-40r).** When the file isn't rewritten because only `generated:` would differ, the manifest entry's `sources` are still updated to the new value.
- **Time (P-49).** Microseconds are truncated, not rounded.
- **Line endings (P-50).** `\r\n` and lone `\r` in `body` and `extra` values are converted to `\n` (in `extra` scalars a newline forces quoting).
- **Field rules (P-51).** `kind="companion"` requires non-empty `sources` and a `source_hash`; `source_hash` (and `source`) given for any other kind raises `ArchivistError`. The title is written verbatim.
- **Paths (P-52).** `remove_generated` validates `path` by the same rules as `write_generated` (ArchivistError). The `.md` extension must be lower-case. A folder at a candidate name counts as taken.

## Clarifications, round 3 (P-54 to P-58, from review)
- **Publish without clobbering (P-54).** A new file at a free name is published with a no-replace operation (`os.link(tmp, target)` then unlink the temp file; fail if the target appeared). A reused name is re-checked (exact name, hash) immediately before `os.replace`. If a user file appears in between, treat the name as taken and continue down the ladder.
- **Exact on-disk names (P-55).** Before deleting or replacing, confirm the exact on-disk name (from `os.listdir` of the parent) equals the manifest path's name: an exact match always wins over a normalisation (NFC/NFD) or case-insensitive match. A user file differing only by case or Unicode form is never deleted or replaced; for the ladder it counts as taken.
- **Portable path rules (P-56).** Paths are rejected (ArchivistError) if any component contains `:` or one of `< > " | ? *` or a control character, ends with a space or `.`, or is a Windows reserved name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`, any case, with or without extension). NTFS junctions are treated like symlinks (`Path.is_junction()`).
- **Integer quoting (P-57).** Any value matching `[-+]?[0-9_]+` (and the other YAML int forms) is quoted, e.g. `08`, `+089`, `0_9`, `+_1`.
- **remove_generated semantics (P-58).** It always drops the manifest entry for a valid manifest path. It deletes the file only if it's a regular file (not a symlink) with the exact name, under no symlinked or junction parent; a folder, a symlink, or a symlinked parent is left alone, without raising.
- **Stale entries (P-59).** When a reused manifest name is now held by a user file (lookalike or race), the old manifest entry is dropped, so the user's file is treated as a source again.
- **Legacy paths (P-60).** `remove_generated` accepts any path already in the manifest even if it breaks P-56 (traversal is still rejected), so old entries can be dropped. If hard links aren't supported, a new file is created with O_EXCL instead (never overwrites; not atomic).

## Writer-owned publication

Writers can supply a verified lexical `existing_parent` spelling for a real on-disk parent, even when the parent name itself is not portable. Only the generated basename must be portable in this mode. `owned_entries` limits reuse to planned ownership; `reserved_names` prevents another planned identity's basename from being taken in a fallback. With `root_identity`, reject a rebound root and use descriptor-anchored publication. Stale cleanup with `expected_entry` verifies matching manifest ownership and exact on-disk bytes before removing the file. Ordinary callers retain round-3 behavior if the optional guards are absent.

## Correction-aware publication (D58 phase 2)

Writers passes `correction` (the trusted baseline to store on the entry; its `last_accepted_hash` is set to the written hash) and, for a user-edited file it has classified, `accepted_edit = (entry, observed_hash)`. With `accepted_edit`, the edited file may be replaced only while the manifest entry still equals `entry` and the exact on-disk bytes still hash to `observed_hash`; any other state (changed entry, re-edited, replaced by a user file, renamed) raises `EditedFileError` and writes nothing. Without `correction`, an existing entry keeps its prior correction metadata. Entries flagged `user_managed_aliases` (D101) are never rewritten or removed (`EditedFileError`). `remove_generated(..., expected_entry=..., accepted_edit=...)` likewise unlinks an accepted edited file only at its exact observed hash.

## Libraries
Python stdlib, pydantic and the existing `archivist.scan`. No YAML library (a YAML parser may be used in tests only if one is already installed; otherwise test the quoting rules by string comparison).
