# Scan and manifest — contract

Module: `archivist.scan` (Python, thin wrapper) over `archivist._core` (Rust, PyO3; D32, D45). Read docs/contracts/common.md first.
SPEC: D8, D12, D15, D22, D52–D60. Provisional items: P-8 to P-17 in PROGRESS.md.

## Typed objects (pydantic, per common.md)

```python
ManifestKind = Literal["companion", "entity", "folder_summary", "aliases"]

class CorrectionRemoval(BaseModel):
    section: str; key: str
    source: str | None = None
    entity: str | None = None
    entity_type: str | None = None
    alias: str | None = None
    quote: str | None = None

class CorrectionReplacement(BaseModel):
    section: str; text: str
    source_fingerprint: str | None = None

class CorrectionState(BaseModel):
    baseline_body: str
    source_fingerprint: str | None = None
    last_accepted_hash: str | None = None
    user_managed_aliases: bool = False
    removals: tuple[CorrectionRemoval, ...] = ()
    replacements: tuple[CorrectionReplacement, ...] = ()
    identity: str | None = None
    title: str | None = None
    header: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    mention_rules: tuple[tuple[str, CorrectionRemoval], ...] = ()
    alias_rules: tuple[CorrectionRemoval, ...] = ()
    companion_entities: bool = False
    alias_rows: tuple[tuple[str, tuple[str, ...]], ...] | None = None

class ManifestEntry(BaseModel):
    path: str                      # vault-relative path of the generated file (actual name, D60)
    kind: ManifestKind
    hash: str                      # "sha256:<hex>" of last published or explicitly acknowledged bytes
    sources: tuple[str, ...] = ()  # vault-relative source files or folders; () = none (e.g. entity pages)
    correction: CorrectionState | None = None  # optional D58 metadata in v1, see Writers

class ScanError(BaseModel):
    path: str
    message: str

class ScanResult(BaseModel):
    new: tuple[str, ...]
    changed: tuple[str, ...]
    deleted: tuple[str, ...]
    orphaned: tuple[str, ...]
    edited: tuple[str, ...]
    missing: tuple[str, ...]
    errors: tuple[ScanError, ...]
    stale: bool
```

## Functions and classes

```python
def hash_file(path: str | os.PathLike) -> str
def default_state_path(root: str | os.PathLike) -> pathlib.Path
def scan(root, *, state_path: str | os.PathLike | None = None, include_hidden: bool = False) -> ScanResult
def commit_state(root, paths: Iterable[str], *, state_path=None) -> None

class Manifest:
    @classmethod
    def load(cls, root) -> "Manifest"        # reads <root>/.archivist/manifest.json; missing file -> empty manifest
    def get(self, path: str) -> ManifestEntry | None
    def record(self, entry: ManifestEntry) -> None   # insert or replace by path
    def remove(self, path: str) -> None              # no error if absent
    def entries(self) -> tuple[ManifestEntry, ...]   # sorted by path
    def retire_correction(self, identity: str, state: CorrectionState) -> None
    def retired_corrections(self) -> tuple[tuple[str, CorrectionState], ...]  # sorted by identity
    def forget_retired_correction(self, identity: str) -> None
    def save(self) -> None                           # atomic write; creates <root>/.archivist/ if needed
```

## Behaviour

**Sources.** A source is a regular file under `root` whose extension (case-insensitive) is one of (P-8):
text `.md .markdown .txt`; PDF `.pdf`; image `.png .jpg .jpeg .webp .tif .tiff .bmp .gif`; audio `.mp3 .m4a .wav .ogg .oga .opus .flac .aac`. Excluded:
- any path with a component starting with `.`, unless `include_hidden=True` (D57); `.archivist/` is always excluded, even then (P-9);
- symlinks, to files or folders; symlinked folders are not traversed (D57);
- generated files: every path in the manifest, and every `.md` file whose YAML frontmatter (first line `---`, closed by a later `---` line) has a top-level `archivist` key (P-10).

**State record (P-11).** A per-notes-folder record of each source's size, mtime (ns) and hash, kept outside the notes folder. Default location: `platformdirs.user_data_dir("archivist")/vaults/<sha256 hex of the resolved absolute root path>/state.json` (D22, D53). `commit_state` updates it after a successful sync: for each given path, an existing source is recorded (size, mtime, hash); a path that is no longer a source is removed. Paths not given are left alone. Writes are atomic and create parent folders.

**Lists.**
- `new`: sources without a state record.
- `changed`: sources with a record whose content differs (D56). When size and mtime both equal the record, the file is treated as unchanged without hashing (P-12). Touching a file without editing it is not a change.
- `deleted`: state records whose path is no longer a source.
- For each manifest entry, in this order (each entry lands in at most one list, P-13):
  - `orphaned`: `sources` is non-empty and none of them exists on disk (file or folder; the root `""` always exists);
  - `missing`: the generated file doesn't exist on disk (it will be recreated, D59);
  - `edited`: the file exists and its hash differs from the manifest hash (a user correction, D58).
- `errors`: files that can't be read (e.g. permission denied), with a message. They appear in no other list, and scanning continues (P-14).

**Staleness (P-15).** `stale` is true if any of new, changed, deleted, orphaned, missing or edited is non-empty, or no state record exists yet for this root.

**Safety (D8).** `scan` and `hash_file` write nothing anywhere. `commit_state` writes only the state file (plus a temp file next to it). `Manifest.save` writes only `<root>/.archivist/manifest.json` (plus a temp file in the same folder).

**Errors (P-16).** A manifest that isn't valid JSON or has an unknown `version` raises `ManifestError`; a corrupt state file raises `StateError`. A `root` that doesn't exist or isn't a folder raises `ArchivistError`.

## Clarifications, round 2 (P-27 to P-33)
- **commit_state signature (P-27).** `commit_state(root, paths: Iterable[str] | Mapping[str, str], *, state_path=None, include_hidden=False)`. When given a mapping `{path: hash}` (the hash of the content the sync actually processed), a path whose current content hash differs from the given hash is NOT recorded (its old record, or absence of one, is kept), so the edit shows up as changed/new at the next scan. With a plain iterable, the current content is recorded as before.
- **Same filter (P-28).** `commit_state` applies the same source rules as `scan` (extensions, hidden/`include_hidden`, `.archivist`, symlinks, generated files). A given path that isn't a source under those rules has its record removed. A malformed path (absolute, `..`, backslash, leading `./`) raises `ArchivistError`. Exception: on POSIX a path containing `\\` or a drive-like prefix (`C:x.md`) is accepted when it exists under the root or already has a state record, because it can be a source's literal name.
- **Empty commit (P-29).** `commit_state(root, [])` creates the state file if it doesn't exist, so an empty or fully synced folder is no longer stale. A corrupt existing state file makes `commit_state` raise `StateError` (it never silently overwrites).
- **`.archivist` (P-9, revised).** A folder named `.archivist` is excluded at any depth, even with `include_hidden=True`.
- **Errors and staleness (P-15, revised).** `errors` alone doesn't make `stale` true.
- **Unicode names (P-30).** A file stored on disk with a decomposed (NFD) name is reported by its NFC path, and `commit_state` and the manifest checks find it by that NFC path.
- **Marker detection (P-10, revised).** Only `.md` files (extension any case). The file may start with a UTF-8 BOM; lines may end in LF or CRLF; the frontmatter must be closed by a `---` line; the `archivist` key must be top-level (column 0); any value, including empty, counts.
- **Manifest version (P-31).** `version` must be the integer 1. A string, null, missing key, unknown entry fields or unknown kinds raise `ManifestError`.
- **Default state path (P-32).** The directory name is the SHA-256 hex of `str(resolved absolute root)` encoded as UTF-8.
- **Existence for orphan checks (P-33).** "Exists on disk" means any file or folder, source or not.

## Clarifications, round 3 (P-45 to P-48, from review)
- **Never leave the notes folder (P-45).** No operation follows a symlink anywhere: `Manifest.save` raises `ManifestError` (and writes nothing) if `<root>/.archivist` exists and is not a real folder (symlink included); manifest checks (orphaned/missing/edited) treat a generated path whose file or any parent folder is a symlink as not present on disk (so not hashed, not read); `source_exists` for orphan checks likewise never traverses a symlinked folder.
- **Cheap rescans (P-46).** A candidate source whose size and mtime match its state record is classified without opening it. The frontmatter marker check reads at most the first 64 KiB of a `.md` file.
- **Manifest stat cache (P-47).** Manifest entries in the JSON file may carry optional `size` and `mtime_ns` (internal; not fields of `ManifestEntry`). `Manifest.record` stores the current size/mtime of the file when it exists on disk and its hash equals the entry hash; `scan` then skips re-hashing a generated file whose size and mtime match. Manifests without these fields stay valid (version 1).
- **Concurrency (P-48).** `commit_state` and `Manifest.save` are serialised within a process (lock). Only one process (the engine, D26) syncs a notes folder at a time; cross-process locking is out of scope.
- Performance: Unicode (NFC) lookups build one normalised-name map per folder per scan, batched without re-taking the Python lock per name; error-coverage checks use prefix/range lookups. A 100k-file folder must scan in roughly linear time.

## File formats (internal, P-17)
- Manifest: `{"version": 1, "files": {"<path>": {"kind": "...", "hash": "sha256:...", "sources": ["..."]}}}`, UTF-8 JSON. Writers will extend it later (corrections, D58) with a version bump.
- State: `{"version": 1, "root": "<abs root>", "files": {"<path>": {"size": int, "mtime_ns": int, "hash": "sha256:..."}}}`. Tests must not build this file by hand; use `commit_state`.

## Libraries
Rust: pyo3, walkdir, sha2, serde, serde_json (D52); std only otherwise. Python: pydantic, platformdirs, stdlib. Any other dependency: stop and ask the lead.
