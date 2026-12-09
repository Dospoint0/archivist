"""Writers, phase 1 (docs/contracts/writers.md, "Phase 1 public API").

Turns extraction results, Summarizer output and the manifest into generated
files: entity pages (D19–D21, D95–D98, D103), folder summaries (D7, D14,
D99), `_aliases.md` files (D23, D25, D30, D100, D101) and link companions
(D68, S-7), and removes stale generated files (D15, D102). Model-free (D71).

Three steps: `snapshot` reads the notes folder (no writes), `plan` is pure,
`write` publishes through `archivist.generated` only. Phase 1 never
overwrites or removes a generated file the user edited; it reports it.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import stat
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime

import yaml
from pydantic import BaseModel, ConfigDict

from archivist.errors import ArchivistError, EditedFileError
from archivist.facts import (
    AliasRow,
    FactStore,
    SavedAliases,
    SavedEntity,
    SavedFolder,
    WriterState,
)
from archivist.generated import WARNING, remove_generated, render_generated, write_generated
from archivist.scan import Manifest, ManifestEntry, ManifestKind, hash_file
from archivist.types import ExtractionResult, Fact, Location

__all__ = [
    "ALIASES_COMMENT",
    "AliasRow",
    "AliasesFile",
    "CompanionInfo",
    "FolderSummary",
    "PendingAlias",
    "RenderedFile",
    "ResolvedEntity",
    "SavedAliases",
    "SavedEntity",
    "SavedFolder",
    "VaultSnapshot",
    "WriteProblem",
    "WriteReport",
    "WriterPlan",
    "WriterState",
    "entity_file_name",
    "plan",
    "resolve_entities",
    "snapshot",
    "write",
]

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")

ALIASES_COMMENT = "<!-- You may edit this file to correct aliases. -->"
ALIASES_NAME = "_aliases.md"  # D30
ENTITIES_HEADING = "## Entities"

_SOURCE_EXTENSIONS = frozenset(
    ".md .markdown .txt .pdf .png .jpg .jpeg .webp .tif .tiff .bmp .gif "
    ".mp3 .m4a .wav .ogg .oga .opus .flac .aac".split()
)  # P-8
_TEXT_EXTENSIONS = frozenset({".md", ".markdown", ".txt"})  # S-7
_HEADER_KEYS = frozenset({"archivist", "source", "source_hash", "model", "generated"})
_D103_ILLEGAL = frozenset('\\/:*?"<>|#^[]')
_MAX_NAME = 100
_ENTITY_LINE = re.compile(r"- \[\[[^\[\]|]+\|[^\[\]]*\]\]")
_ALIAS_ROW = re.compile(r"-[ \t]+(?P<name>[^:]*?)[ \t]*:(?P<aliases>.*)")
_MARKER = re.compile(r"archivist[ \t]*:")


# ---------------------------------------------------------------- typed objects


class CompanionInfo(BaseModel):
    """An unedited converter companion found on disk (its body is preserved)."""

    model_config = _MODEL_CONFIG

    path: str
    source: str
    source_hash: str
    model: str
    title: str
    body: str  # converted body, without a trailing writer `## Entities` section
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()


class AliasesFile(BaseModel):
    """An `_aliases.md` the user edited (D25): its parsed rows."""

    model_config = _MODEL_CONFIG

    path: str
    rows: tuple[AliasRow, ...]


class VaultSnapshot(BaseModel):
    """What `plan` needs to know about the notes folder; built by `snapshot`."""

    model_config = _MODEL_CONFIG

    root_name: str
    sources: tuple[str, ...]
    text_hashes: tuple[tuple[str, str], ...] = ()
    folders: tuple[str, ...] = ("",)
    taken: tuple[str, ...] = ()
    manifest: tuple[ManifestEntry, ...] = ()
    edited: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    companions: tuple[CompanionInfo, ...] = ()
    user_aliases: tuple[AliasesFile, ...] = ()


class FolderSummary(BaseModel):
    """Summarizer output for one folder (D71, D99)."""

    model_config = _MODEL_CONFIG

    folder: str
    text: str
    model: str


class ResolvedEntity(BaseModel):
    """One vault-wide entity after merging (D91) with its ordered mentions (D96)."""

    model_config = _MODEL_CONFIG

    identity: str
    name: str
    type: str
    aliases: tuple[str, ...]
    facts: tuple[Fact, ...]
    folder: str


class RenderedFile(BaseModel):
    """One generated file the plan wants written (P-122)."""

    model_config = _MODEL_CONFIG

    identity: str
    requested_path: str
    kind: ManifestKind
    title: str
    body: str
    model: str
    sources: tuple[str, ...]
    source_hash: str | None = None
    extra: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    links: tuple[str, ...] = ()


class PendingAlias(BaseModel):
    """An alias found after the user edited `_aliases.md`, for `archivist status` (D101)."""

    model_config = _MODEL_CONFIG

    file: str
    entity: str
    alias: str


class WriterPlan(BaseModel):
    model_config = _MODEL_CONFIG

    files: tuple[RenderedFile, ...]
    stale_owned_paths: tuple[str, ...]
    pending_aliases: tuple[PendingAlias, ...]
    kept_edited: tuple[str, ...] = ()
    state: WriterState = WriterState()
    previous: WriterState = WriterState()


class WriteProblem(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    message: str


class WriteReport(BaseModel):
    model_config = _MODEL_CONFIG

    written: tuple[str, ...]
    removed: tuple[str, ...]
    kept_edited: tuple[str, ...]
    pending_aliases: tuple[PendingAlias, ...]
    errors: tuple[WriteProblem, ...]
    state: WriterState


# ---------------------------------------------------------------- small helpers


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _key(name: str) -> str:
    """Merge key: NFC casefold with whitespace collapsed (D91, D103)."""
    collapsed = " ".join(name.split())
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", collapsed).casefold())


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _natkey(text: str) -> tuple[tuple[object, ...], str]:
    """Natural sort key ("file2" before "file10"), then the raw string."""
    parts = re.split(r"(\d+)", text.casefold())
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts)), text


def _parent(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _basename(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _join(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _ext(path: str) -> str:
    return os.path.splitext(_basename(path))[1].lower()


def _is_text(path: str) -> bool:
    return _ext(path) in _TEXT_EXTENSIONS


def _lca(files: Iterable[str]) -> str:
    """Lowest common folder of the files' parent folders (D95)."""
    common: list[str] | None = None
    for file in files:
        parts = file.split("/")[:-1]
        if common is None:
            common = parts
            continue
        i = 0
        while i < len(common) and i < len(parts) and common[i] == parts[i]:
            i += 1
        common = common[:i]
    return "/".join(common or [])


def _clean_display(text: str) -> str:
    """Link display text: no characters that would break a wikilink."""
    return _one_line(re.sub(r"[\[\]|]", " ", text))


def _clean_anchor(text: str) -> str:
    return _one_line(re.sub(r"[\[\]|#^]", " ", text))


def _file_display(path: str) -> str:
    """File name without a final `.md` (`session3`, `x.m4a`, `notes.txt`)."""
    name = _basename(path)
    if name.lower().endswith(".md") and len(name) > 3:
        name = name[:-3]
    return _clean_display(name)


def _page_target(path: str) -> str:
    """Wikilink target of a generated page: vault path without `.md` (P-123)."""
    return path[:-3] if path.endswith(".md") else path


def _page_link(path: str, display: str) -> str:
    return f"[[{_page_target(path)}|{_clean_display(display)}]]"


def _anchor(location: Location) -> str | None:
    if location.heading is not None:
        anchor = _clean_anchor(location.heading)
        return anchor or None
    if location.page is not None:
        return f"Page {location.page}"  # D78
    if location.timestamp is not None:
        return location.timestamp  # D82, D97
    return None


def _source_link(file: str, location: Location) -> str:
    """`[[session3.md#Tavern|session3 › Tavern]]` (D97, D69)."""
    display = _file_display(file)
    anchor = _anchor(location)
    if anchor is None:
        return f"[[{file}|{display}]]"
    return f"[[{file}#{anchor}|{display} › {anchor}]]"


def entity_file_name(name: str) -> str:
    """D103 file name of an entity page: `_` + sanitized name + `.md`."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    text = _nfc(name)
    text = "".join(
        "-" if ch in _D103_ILLEGAL or unicodedata.category(ch) in ("Cc", "Zl", "Zp") else ch
        for ch in text
    )
    text = text.strip(" .")[:_MAX_NAME].strip(" .")
    if not text:
        text = "entity-" + hashlib.sha256(_key(name).encode("utf-8")).hexdigest()[:8]
    return f"_{text}.md"


def _ladder_index(name: str, requested: str) -> int | None:
    """k if `name` is `"_"*k + requested`, else None."""
    if not name.endswith(requested):
        return None
    head = name[: len(name) - len(requested)]
    return len(head) if head == "_" * len(head) else None


# ---------------------------------------------------------------- snapshot (reads only)


def _is_link(entry: os.DirEntry) -> bool:
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)
    return bool(is_junction and is_junction())


def _has_marker(path: str) -> bool:
    """P-10: `.md` with YAML frontmatter holding a top-level `archivist` key."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(64 * 1024)
    except OSError:
        return False
    text = head.decode("utf-8", errors="replace")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0] != "---":
        return False
    found = False
    for line in lines[1:]:
        if line == "---":
            return found
        if _MARKER.match(line):
            found = True
    return False


def _without_generated(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[0] == "---":
        for i in range(1, len(lines)):
            if lines[i] == "---":
                break
            if lines[i].startswith("generated:"):
                return lines[:i] + lines[i + 1 :]
    return lines


def _parse_generated(text: str) -> tuple[dict, str, str] | None:
    """(header, title, body) of a file in the exact common.md layout, else None."""
    lines = text.split("\n")
    if len(lines) < 5 or lines[0] != "---":
        return None
    try:
        close = lines.index("---", 1)
    except ValueError:
        return None
    try:
        header = yaml.safe_load("\n".join(lines[1:close]))
    except yaml.YAMLError:
        return None
    rest = lines[close + 1 :]
    if not isinstance(header, dict) or len(rest) < 3 or rest[0] != WARNING or rest[1] != "":
        return None
    if not rest[2].startswith("# "):
        return None
    title = rest[2][2:]
    body_lines = rest[3:]
    if body_lines and body_lines[0] == "":
        body_lines = body_lines[1:]
    return header, title, "\n".join(body_lines).rstrip("\n")


def _strip_entities(body: str) -> str:
    """Remove a trailing writer `## Entities` section (only entity link lines)."""
    lines = body.split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if lines[i] == ENTITIES_HEADING:
            if all(line == "" or _ENTITY_LINE.fullmatch(line) for line in lines[i + 1 :]):
                return "\n".join(lines[:i]).rstrip("\n")
            return body
    return body


def _companion_info(entry: ManifestEntry, file: pathlib.Path) -> CompanionInfo | None:
    """A converter companion's preserved parts, if they reproduce the file exactly."""
    try:
        text = file.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    parsed = _parse_generated(text)
    if parsed is None:
        return None
    header, title, body = parsed
    model, source_hash = header.get("model"), header.get("source_hash")
    if not isinstance(model, str) or not isinstance(source_hash, str):
        return None
    extra: list[tuple[str, str | tuple[str, ...]]] = []
    for key, value in header.items():
        if key in _HEADER_KEYS:
            continue
        if isinstance(value, str):
            extra.append((key, value))
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            extra.append((key, tuple(value)))
        else:
            return None
    try:
        again = render_generated(
            kind="companion", title=title, body=body, model=model,
            generated=datetime(2000, 1, 1), source=_basename(entry.sources[0]),
            source_hash=source_hash, extra=dict(extra),
        )
    except (ArchivistError, TypeError):
        return None
    if _without_generated(again) != _without_generated(text):
        return None  # cannot reproduce it faithfully: leave the file alone
    return CompanionInfo(
        path=entry.path, source=entry.sources[0], source_hash=source_hash, model=model,
        title=title, body=_strip_entities(body), extra=tuple(extra),
    )


def _parse_alias_rows(text: str) -> tuple[AliasRow, ...]:
    """Rows `- Name: alias, alias` of a user-edited `_aliases.md` (untrusted text)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[0].lstrip("\ufeff") == "---":
        try:
            lines = lines[lines.index("---", 1) + 1 :]
        except ValueError:
            pass
    rows = []
    for line in lines:
        match = _ALIAS_ROW.fullmatch(line.rstrip())
        if match is None:
            continue
        name = _one_line(match["name"])
        if not name:
            continue
        aliases = tuple(_one_line(a) for a in match["aliases"].split(",") if _one_line(a))
        rows.append(AliasRow(name=name, aliases=aliases))
    return tuple(rows)


def snapshot(
    root: str | os.PathLike, manifest: Manifest, *, include_hidden: bool = False
) -> VaultSnapshot:
    """Read what `plan` needs from the notes folder. Writes nothing."""
    if not isinstance(manifest, Manifest):
        raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
    root_path = pathlib.Path(os.fsdecode(os.fspath(root)))
    if not root_path.is_dir():
        raise ArchivistError(f"notes folder does not exist or is not a folder: {root_path}")
    root_path = root_path.absolute()
    if root_path.resolve() != manifest.root.resolve():
        raise ArchivistError(f"manifest belongs to {manifest.root}, not to {root_path}")

    entries = manifest.entries()
    generated_paths = {e.path for e in entries}
    folders = [""]
    taken: list[str] = []
    files: list[tuple[str, str]] = []
    listing: dict[str, set[str]] = {}
    stack: list[tuple[str, str]] = [("", str(root_path))]
    while stack:
        rel, absolute = stack.pop()
        try:
            with os.scandir(absolute) as it:
                found = list(it)
        except OSError:
            continue
        listing[rel] = {e.name for e in found}
        for entry in found:
            name = _nfc(entry.name)
            path = _join(rel, name)
            taken.append(path)
            if _is_link(entry):
                continue
            hidden = name.startswith(".")
            try:
                if entry.is_dir(follow_symlinks=False):
                    if name != ".archivist" and (include_hidden or not hidden):
                        folders.append(path)
                        stack.append((path, entry.path))
                elif entry.is_file(follow_symlinks=False) and (include_hidden or not hidden):
                    files.append((path, entry.path))
            except OSError:
                continue

    sources: list[str] = []
    text_hashes: list[tuple[str, str]] = []
    for path, absolute in files:
        ext = _ext(path)
        if ext not in _SOURCE_EXTENSIONS or path in generated_paths:
            continue
        if ext == ".md" and _has_marker(absolute):
            continue
        if ext in _TEXT_EXTENSIONS:
            try:
                text_hashes.append((path, hash_file(absolute)))
            except OSError:
                continue
        sources.append(path)
    source_set = set(sources)

    edited: list[str] = []
    missing: list[str] = []
    companions: list[CompanionInfo] = []
    user_aliases: list[AliasesFile] = []
    for entry in entries:
        file = _on_disk(root_path, entry.path, listing)
        if file is None:
            missing.append(entry.path)
            continue
        if file == "other":
            edited.append(entry.path)
            continue
        try:
            current = hash_file(file)
        except OSError:
            edited.append(entry.path)
            continue
        if current != entry.hash:
            edited.append(entry.path)
            if entry.kind == "aliases":
                try:
                    text = file.read_bytes().decode("utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                user_aliases.append(AliasesFile(path=entry.path, rows=_parse_alias_rows(text)))
            continue
        if (
            entry.kind == "companion"
            and entry.sources
            and entry.sources[0] in source_set
            and not _is_text(entry.sources[0])
        ):
            info = _companion_info(entry, file)
            if info is not None:
                companions.append(info)

    return VaultSnapshot(
        root_name=root_path.name,
        sources=tuple(sorted(sources)),
        text_hashes=tuple(sorted(text_hashes)),
        folders=tuple(sorted(folders)),
        taken=tuple(sorted(set(taken))),
        manifest=entries,
        edited=tuple(sorted(edited)),
        missing=tuple(sorted(missing)),
        companions=tuple(sorted(companions, key=lambda c: c.path)),
        user_aliases=tuple(sorted(user_aliases, key=lambda a: a.path)),
    )


def _on_disk(
    root_path: pathlib.Path, path: str, listing: dict[str, set[str]]
) -> pathlib.Path | str | None:
    """The regular file at exactly `path` (no symlinked parents), "other", or None."""
    parts = path.split("/")
    current = root_path
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink() or current.is_junction() or not current.is_dir():
            return None
    folder = _parent(path)
    names = listing.get(folder)
    if names is None:
        try:
            names = set(os.listdir(current))
        except OSError:
            return None
        listing[folder] = names
    if parts[-1] not in {_nfc(n) for n in names}:
        return None
    exact = next((n for n in names if _nfc(n) == parts[-1]), parts[-1])
    target = current / exact
    try:
        mode = os.lstat(target).st_mode
    except OSError:
        return None
    if stat.S_ISLNK(mode):
        return None
    return target if stat.S_ISREG(mode) else "other"


# ---------------------------------------------------------------- entity resolution (pure)


class _Union:
    """Union-find over merge keys with cannot-link pairs (D100 un-merges)."""

    def __init__(self, forbidden: set[tuple[str, str]]) -> None:
        self.parent: dict[str, str] = {}
        self.members: dict[str, set[str]] = {}
        self.forbidden = forbidden

    def add(self, key: str) -> None:
        if key not in self.parent:
            self.parent[key] = key
            self.members[key] = {key}

    def find(self, key: str) -> str:
        self.add(key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a: str, b: str, *, check: bool) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if check:
            left, right = self.members[ra], self.members[rb]
            for x, y in self.forbidden:
                if (x in left and y in right) or (y in left and x in right):
                    return
        keep, gone = (ra, rb) if ra < rb else (rb, ra)
        self.parent[gone] = keep
        self.members[keep] |= self.members.pop(gone)


class _Resolved:
    def __init__(self, entity: ResolvedEntity, keys: frozenset[str]) -> None:
        self.entity = entity
        self.keys = keys


def _live_files(snap: VaultSnapshot) -> set[str]:
    sources = set(snap.sources)
    live = set(sources)
    for entry in snap.manifest:
        if entry.kind == "companion" and entry.sources and entry.sources[0] in sources:
            live.add(entry.path)
    return live


def _fact_order(fact: Fact) -> tuple[object, ...]:
    return (fact.date, _natkey(fact.source.file), fact.position, fact.kind, fact.text)


def _order_facts(facts: list[Fact]) -> list[Fact]:
    """D96 order; exact duplicates dropped; bare mentions only where a note has no fact."""
    with_facts = {f.source.file for f in facts if f.kind == "fact"}
    ordered = sorted(facts, key=_fact_order)
    result: list[Fact] = []
    seen: set[tuple[object, ...]] = set()
    mention_files: set[str] = set()
    for fact in ordered:
        if fact.kind == "mention":
            if fact.source.file in with_facts or fact.source.file in mention_files:
                continue
            mention_files.add(fact.source.file)
        ident = (fact.kind, _one_line(fact.text), fact.source.file, fact.source.location)
        if ident in seen:
            continue
        seen.add(ident)
        result.append(fact)
    return result


def _resolve(
    snap: VaultSnapshot, results: Sequence[ExtractionResult], state: WriterState
) -> list[_Resolved]:
    if not isinstance(snap, VaultSnapshot):
        raise TypeError(f"expected VaultSnapshot, got {type(snap).__name__}")
    if not isinstance(state, WriterState):
        raise TypeError(f"expected WriterState, got {type(state).__name__}")
    results = list(results)
    for result in results:
        if not isinstance(result, ExtractionResult):
            raise TypeError(f"expected ExtractionResult, got {type(result).__name__}")
    live = _live_files(snap)
    results = sorted((r for r in results if r.file in live), key=lambda r: r.file)

    # Suppressed pairs: in the saved baseline of an edited file but not in the user's rows.
    baselines = {b.path: b for b in state.aliases}
    forbidden: set[tuple[str, str]] = set()
    for user_file in snap.user_aliases:
        base = baselines.get(user_file.path)
        if base is None:
            continue
        user_pairs = {(_key(r.name), _key(a)) for r in user_file.rows for a in r.aliases}
        for row in base.rows:
            for alias in row.aliases:
                pair = (_key(row.name), _key(alias))
                if pair not in user_pairs and pair[0] != pair[1]:
                    forbidden.add(pair)

    spelling: dict[str, str] = {}

    def spell(name: str) -> str:
        key = _key(name)
        if key and key not in spelling:
            spelling[key] = _one_line(name)
        return key

    union = _Union(forbidden)
    user_names: list[str] = []
    for user_file in snap.user_aliases:
        for row in user_file.rows:
            name_key = spell(row.name)
            if not name_key:
                continue
            user_names.append(name_key)
            union.add(name_key)
            for alias in row.aliases:
                alias_key = spell(alias)
                if alias_key:
                    union.union(name_key, alias_key, check=False)

    facts_by_key: list[tuple[str, Fact]] = []
    types: list[tuple[str, str]] = []
    for result in results:
        for entity in result.entities:
            name_key = spell(entity.name)
            if not name_key:
                continue
            union.add(name_key)
            types.append((name_key, _one_line(entity.type).lower()))
            for alias in entity.aliases:
                alias_key = spell(alias)
                if alias_key and alias_key != name_key:
                    union.union(name_key, alias_key, check=True)
        for fact in result.facts:
            if fact.source.file not in live:
                continue
            key = spell(fact.entity)
            if key:
                union.add(key)
                facts_by_key.append((key, fact))

    groups: dict[str, list[Fact]] = {}
    for key, fact in facts_by_key:
        groups.setdefault(union.find(key), []).append(fact)

    saved_by_key = {
        s.identity.removeprefix("entity:"): s for s in state.entities
        if s.identity.startswith("entity:")
    }
    resolved: list[_Resolved] = []
    for root_key, facts in groups.items():
        keys = frozenset(union.members[root_key])
        ordered = _order_facts(facts)
        saved = sorted(k for k in keys if k in saved_by_key)
        user = next((k for k in user_names if k in keys), None)
        if user is not None:
            display = spelling[user]
        elif saved:
            display = _one_line(saved_by_key[saved[0]].name) or spelling[saved[0]]
        else:
            display = spelling[_key(ordered[0].entity)]
        identity = "entity:" + (saved[0] if saved else _key(display))
        display_key = _key(display)
        aliases = sorted(
            {spelling[k] for k in keys if k != display_key and k in spelling},
            key=lambda a: (_key(a), a),
        )
        counts: dict[str, int] = {}
        for key, kind in types:
            if key in keys and kind:
                counts[kind] = counts.get(kind, 0) + 1
        first_type = next((kind for key, kind in types if key in keys and kind), "")
        best = max(counts.values(), default=0)
        type_ = next(
            (kind for key, kind in types if key in keys and counts.get(kind) == best), first_type
        )
        entity = ResolvedEntity(
            identity=identity,
            name=display,
            type=type_,
            aliases=tuple(aliases),
            facts=tuple(f.model_copy(update={"entity": display}) for f in ordered),
            folder=_lca(f.source.file for f in ordered),
        )
        resolved.append(_Resolved(entity, keys))
    resolved.sort(key=lambda r: r.entity.identity)
    return resolved


def resolve_entities(
    snapshot: VaultSnapshot,
    results: Sequence[ExtractionResult],
    *,
    state: WriterState = WriterState(),
) -> tuple[ResolvedEntity, ...]:
    """Vault-wide merged entities with their ordered mentions (D91, D95, D96). Pure."""
    return tuple(r.entity for r in _resolve(snapshot, results, state))


# ---------------------------------------------------------------- allocation (pure, D60, P-122)


class _Allocator:
    def __init__(self, snap: VaultSnapshot) -> None:
        self.manifest = {e.path: e for e in snap.manifest}
        self.disk: dict[str, set[str]] = {}
        for path in snap.taken:
            self.disk.setdefault(_parent(path), set()).add(_key(_basename(path)))
        self.listed: dict[str, set[str]] = {}
        for path in self.manifest:
            self.listed.setdefault(_parent(path), set()).add(_key(_basename(path)))
        self.assigned: dict[str, str] = {}  # path -> identity
        self.assigned_keys: dict[str, set[str]] = {}

    def claim(self, identity: str, path: str) -> None:
        self.assigned[path] = identity
        self.assigned_keys.setdefault(_parent(path), set()).add(_key(_basename(path)))

    def free(self, path: str) -> bool:
        folder, key = _parent(path), _key(_basename(path))
        return not (
            key in self.disk.get(folder, ())
            or key in self.listed.get(folder, ())
            or key in self.assigned_keys.get(folder, ())
        )

    def try_owned(
        self, identity: str, kind: str, requested: str, owned: Iterable[str]
    ) -> str | None:
        """Keep an owned name on the requested ladder, fewest underscores first (P-36r)."""
        folder, name = _parent(requested), _basename(requested)
        best: tuple[int, str] | None = None
        for path in owned:
            entry = self.manifest.get(path)
            if entry is None or entry.kind != kind or _parent(path) != folder:
                continue
            k = _ladder_index(_basename(path), name)
            if k is None or path in self.assigned:
                continue
            if best is None or k < best[0]:
                best = (k, path)
        if best is None:
            return None
        self.claim(identity, best[1])
        return best[1]

    def fresh(self, identity: str, kind: str, requested: str, unclaimed: set[str]) -> str:
        folder, name = _parent(requested), _basename(requested)
        adoptable = sorted(
            (k, path)
            for path in unclaimed
            if path not in self.assigned
            and _parent(path) == folder
            and self.manifest[path].kind == kind
            and (k := _ladder_index(_basename(path), name)) is not None
        )
        if adoptable:
            path = adoptable[0][1]
        else:
            k = 0
            while not self.free(path := _join(folder, "_" * k + name)):
                k += 1
        self.claim(identity, path)
        return path


# ---------------------------------------------------------------- plan (pure)


def _folder_summary_name(folder: str, root_name: str) -> str | None:
    name = _basename(folder) if folder else root_name
    return f"{name}.md" if name else None


def plan(
    snapshot: VaultSnapshot,
    results: Sequence[ExtractionResult],
    *,
    model: str,
    state: WriterState = WriterState(),
    statuses: Mapping[str, str] = {},
    summaries: Sequence[FolderSummary] = (),
) -> WriterPlan:
    """Decide every generated file, its physical name and body. Pure: no I/O."""
    snap = snapshot
    if not isinstance(model, str):
        raise TypeError(f"model must be a str, got {type(model).__name__}")
    for identity, line in statuses.items():
        if not isinstance(identity, str) or not isinstance(line, str):
            raise TypeError("statuses must map entity identities (str) to status lines (str)")
    given_summaries: dict[str, FolderSummary] = {}
    for summary in summaries:
        if not isinstance(summary, FolderSummary):
            raise TypeError(f"expected FolderSummary, got {type(summary).__name__}")
        if summary.folder in given_summaries:
            raise ArchivistError(f"two summaries for folder {summary.folder!r}")
        given_summaries[summary.folder] = summary

    resolved = _resolve(snap, results, state)
    entities = [r.entity for r in resolved]
    sources = set(snap.sources)
    folders = set(snap.folders)
    edited = set(snap.edited)
    manifest = {e.path: e for e in snap.manifest}
    alloc = _Allocator(snap)

    # Converter companions keep their path (written by converters, not allocated here).
    converter = {c.source: c for c in snap.companions}
    for companion in converter.values():
        alloc.claim(f"companion:{companion.source}", companion.path)
    for entry in snap.manifest:  # also edited/missing/unparsed ones whose source lives
        if (
            entry.kind == "companion" and entry.sources and entry.sources[0] in sources
            and not _is_text(entry.sources[0]) and entry.path not in alloc.assigned
        ):
            alloc.claim(f"companion:{entry.sources[0]}", entry.path)

    # Logical files: (identity, kind, requested path, owned candidates).
    logical: list[tuple[str, ManifestKind, str, list[str]]] = []

    def by_folder(kind: str, folder: str) -> list[str]:
        return [
            e.path for e in snap.manifest
            if e.kind == kind and e.sources == (folder,) and _parent(e.path) == folder
        ]

    entity_folders = sorted({e.folder for e in entities})
    for folder in entity_folders:
        logical.append(
            (f"aliases:{folder}", "aliases", _join(folder, ALIASES_NAME), by_folder("aliases", folder))
        )
    summary_folders = []
    for folder in sorted(folders):
        name = _folder_summary_name(folder, snap.root_name)
        if name is None:
            continue
        summary_folders.append(folder)
        logical.append(
            (f"folder:{folder}", "folder_summary", _join(folder, name),
             by_folder("folder_summary", folder))
        )
    saved_paths = {s.identity: s.path for s in state.entities}
    for entity in entities:
        owned = [saved_paths[entity.identity]] if entity.identity in saved_paths else []
        logical.append(
            (entity.identity, "entity", _join(entity.folder, entity_file_name(entity.name)), owned)
        )
    text_hashes = dict(snap.text_hashes)
    text_notes = sorted(s for s in snap.sources if _is_text(s) and s in text_hashes)
    for note in text_notes:
        owned = [
            e.path for e in snap.manifest
            if e.kind == "companion" and e.sources[:1] == (note,) and _parent(e.path) == _parent(note)
        ]
        logical.append((f"companion:{note}", "companion", note + ".md", owned))

    paths: dict[str, str] = {}
    for identity, kind, requested, owned in logical:
        kept_path = alloc.try_owned(identity, kind, requested, owned)
        if kept_path is not None:
            paths[identity] = kept_path
    claimed_entities = set(saved_paths.values())
    unclaimed = {
        e.path for e in snap.manifest
        if e.kind == "entity" and e.path not in claimed_entities and e.path not in edited
    }
    for identity, kind, requested, _owned in logical:
        if identity not in paths:
            pool = unclaimed if kind == "entity" else set()
            paths[identity] = alloc.fresh(identity, kind, requested, pool)

    # ---- render
    files: dict[str, RenderedFile] = {}
    entity_by_id = {e.identity: e for e in entities}
    saved_status = {s.identity: s.status for s in state.entities}
    by_folder_entities: dict[str, list[_Resolved]] = {}
    for r in resolved:
        by_folder_entities.setdefault(r.entity.folder, []).append(r)

    # Your note (D98): sources whose stem matches the name or an alias.
    by_stem: dict[str, list[str]] = {}
    for source in snap.sources:
        by_stem.setdefault(_key(os.path.splitext(_basename(source))[0]), []).append(source)

    new_entities: list[SavedEntity] = []
    for entity in entities:
        status = _one_line(statuses.get(entity.identity, saved_status.get(entity.identity, "")))
        names = {_key(entity.name), *(_key(a) for a in entity.aliases)}
        own = sorted({s for n in names for s in by_stem.get(n, [])})  # P-3 plain path order
        blocks = []
        if status:
            blocks.append(f"**Status:** {status}")
        if own:
            blocks.append(
                "Your note: " + ", ".join(f"[[{s}|{_file_display(s)}]]" for s in own)
            )
        mentions = []
        for fact in entity.facts:
            text = _one_line(fact.text) if fact.kind == "fact" else ""
            mentions.append(
                f"- {fact.date} — {text or 'mentioned'} — "
                f"{_source_link(fact.source.file, fact.source.location)}"
            )
        blocks.append("## Mentions\n\n" + "\n".join(mentions))
        path = paths[entity.identity]
        files[entity.identity] = RenderedFile(
            identity=entity.identity, requested_path=path, kind="entity",
            title=_one_line(entity.name), body="\n\n".join(blocks), model=model, sources=(),
            extra=(("aliases", entity.aliases),) if entity.aliases else (),
        )
        new_entities.append(
            SavedEntity(identity=entity.identity, name=entity.name, path=path, status=status)
        )

    # _aliases.md (D100, D101)
    user_files = {a.path: a for a in snap.user_aliases}
    user_listed: list[tuple[str, set[str]]] = [
        (_key(row.name), {_key(row.name), *(_key(a) for a in row.aliases)})
        for a in snap.user_aliases for row in a.rows
    ]
    pending: list[PendingAlias] = []
    baselines = {b.path: b for b in state.aliases}
    new_aliases: list[SavedAliases] = []
    for folder in entity_folders:
        identity = f"aliases:{folder}"
        path = paths[identity]
        members = sorted(by_folder_entities[folder], key=lambda r: (_key(r.entity.name), r.entity.name))
        if path in edited:
            for r in members:
                covered = set().union(*(keys for row_key, keys in user_listed if row_key in r.keys))
                for alias in r.entity.aliases:
                    if _key(alias) not in covered:
                        pending.append(PendingAlias(file=path, entity=r.entity.name, alias=alias))
            if path in baselines:
                new_aliases.append(baselines[path])
            continue
        rows = tuple(
            AliasRow(name=r.entity.name, aliases=r.entity.aliases)
            for r in members if r.entity.aliases
        )
        body = "\n".join(
            [ALIASES_COMMENT, ""] + [f"- {row.name}: {', '.join(row.aliases)}" for row in rows]
        ).rstrip("\n")
        files[identity] = RenderedFile(
            identity=identity, requested_path=path, kind="aliases", title="Aliases",
            body=body, model=model, sources=(folder,),
        )
        new_aliases.append(SavedAliases(path=path, rows=rows))
    for path, base in baselines.items():  # edited files outside entity folders keep their baseline
        if path in user_files and path in edited and all(b.path != path for b in new_aliases):
            new_aliases.append(base)

    # Folder summaries (D7, D14, D99, S-9)
    saved_folders = {f.folder: f for f in state.folders}
    new_folders: list[SavedFolder] = []
    for folder in summary_folders:
        identity = f"folder:{folder}"
        given = given_summaries.get(folder)
        if given is not None:
            text, summary_model = _one_line(given.text), given.model
        elif folder in saved_folders:
            text, summary_model = saved_folders[folder].summary, saved_folders[folder].model
        else:
            text, summary_model = "", model
        items: list[tuple[str, str, str]] = []  # (display, path, link)
        for source in snap.sources:
            if _parent(source) == folder:
                display = _file_display(source)
                items.append((display, source, f"[[{source}|{display}]]"))
        links = []
        for sub in summary_folders:
            if sub and _parent(sub) == folder:
                display = _basename(sub)
                items.append((display, sub, _page_link(paths[f"folder:{sub}"], display)))
                links.append(f"folder:{sub}")
        items.sort(key=lambda item: (_natkey(item[0]), item[1]))
        contents = "## Contents"
        if items:
            contents += "\n\n" + "\n".join(f"- {link}" for _, _, link in items)
        body = f"{text}\n\n{contents}" if text else contents
        name = _basename(folder) if folder else snap.root_name
        files[identity] = RenderedFile(
            identity=identity, requested_path=paths[identity], kind="folder_summary",
            title=name, body=body, model=summary_model, sources=(folder,), links=tuple(links),
        )
        new_folders.append(SavedFolder(folder=folder, summary=text, model=summary_model))

    # Companions (D68, S-7) and the Entities section of converter companions.
    linked: dict[str, set[str]] = {}
    for entity in entities:
        for fact in entity.facts:
            linked.setdefault(fact.source.file, set()).add(entity.identity)

    def entities_section(file: str) -> tuple[str, tuple[str, ...]]:
        ids = sorted(
            linked.get(file, ()),
            key=lambda i: (_key(entity_by_id[i].name), entity_by_id[i].name, i),
        )
        if not ids:
            return "", ()
        lines = [f"- {_page_link(paths[i], entity_by_id[i].name)}" for i in ids]
        return ENTITIES_HEADING + "\n\n" + "\n".join(lines), tuple(ids)

    for note in text_notes:
        identity = f"companion:{note}"
        body, links = entities_section(note)
        files[identity] = RenderedFile(
            identity=identity, requested_path=paths[identity], kind="companion",
            title=_basename(note), body=body, model=model, sources=(note,),
            source_hash=text_hashes[note], links=links,
        )
    for companion in sorted(converter.values(), key=lambda c: c.source):
        identity = f"companion:{companion.source}"
        section, links = entities_section(companion.path)
        body = companion.body
        if section:
            body = f"{body}\n\n{section}" if body else section
        files[identity] = RenderedFile(
            identity=identity, requested_path=companion.path, kind="companion",
            title=companion.title, body=body, model=companion.model,
            sources=(companion.source,), source_hash=companion.source_hash,
            extra=companion.extra, links=links,
        )

    # Order: aliases, entity, folder summaries deepest first, companions (links resolved last).
    rank = {"aliases": 0, "entity": 1, "folder_summary": 2, "companion": 3}

    def order(f: RenderedFile) -> tuple[object, ...]:
        depth = -len(f.identity.split(":", 1)[1].split("/")) if f.kind == "folder_summary" else 0
        if f.identity == "folder:":
            depth = 0
        return (rank[f.kind], depth, f.identity)

    planned = sorted(files.values(), key=order)
    planned_paths = {f.requested_path for f in planned}
    keep_converter = {
        e.path for e in snap.manifest
        if e.kind == "companion" and e.sources and e.sources[0] in sources
        and not _is_text(e.sources[0])
    }
    stale = sorted(
        p for p in manifest
        if p not in planned_paths and p not in edited and p not in keep_converter
    )
    new_state = WriterState(
        entities=tuple(sorted(new_entities, key=lambda s: s.identity)),
        folders=tuple(sorted(new_folders, key=lambda s: s.folder)),
        aliases=tuple(sorted(new_aliases, key=lambda s: s.path)),
    )
    return WriterPlan(
        files=tuple(f for f in planned if f.requested_path not in edited),
        stale_owned_paths=tuple(stale),
        pending_aliases=tuple(
            sorted(set(pending), key=lambda p: (p.file, _key(p.entity), _key(p.alias), p.alias))
        ),
        kept_edited=tuple(sorted(edited)),
        state=new_state,
        previous=state,
    )


# ---------------------------------------------------------------- write


def _still_ours(root_path: pathlib.Path, entry: ManifestEntry) -> bool:
    """False if a file sits at the entry's exact path with a different hash (user edit)."""
    found = _on_disk(root_path, entry.path, {})
    if found is None:
        return True
    if found == "other":
        return False
    try:
        return hash_file(found) == entry.hash
    except OSError:
        return False


def write(
    root: str | os.PathLike,
    manifest: Manifest,
    plan: WriterPlan,
    *,
    store: FactStore | None = None,
    now: datetime | None = None,
) -> WriteReport:
    """Publish a plan through `archivist.generated`, then remove stale owned files.

    Never raises for a single file: edited files go to `kept_edited`, other
    failures to `errors`. The caller saves the manifest (and the store).
    """
    if not isinstance(plan, WriterPlan):
        raise TypeError(f"expected WriterPlan, got {type(plan).__name__}")
    if not isinstance(manifest, Manifest):
        raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
    root_path = pathlib.Path(os.fsdecode(os.fspath(root))).absolute()
    generated = now if now is not None else datetime.now(UTC)

    written: list[str] = []
    removed: list[str] = []
    kept: set[str] = set(plan.kept_edited)
    errors: list[WriteProblem] = []
    moved: dict[str, tuple[str, str]] = {}
    actual: dict[str, str] = {}
    failed: set[str] = set()

    for file in plan.files:
        body = file.body
        for identity in file.links:
            if identity in moved:
                old, new = moved[identity]
                body = body.replace(f"[[{_page_target(old)}|", f"[[{_page_target(new)}|")
        hidden: list[ManifestEntry] = []
        if file.kind == "entity":
            folder, name = _parent(file.requested_path), _basename(file.requested_path)
            for entry in manifest.entries():
                if entry.kind == "entity" and _parent(entry.path) == folder:
                    k = _ladder_index(_basename(entry.path), name)
                    if k is not None and k > 0:
                        hidden.append(entry)
            for entry in hidden:
                manifest.remove(entry.path)
        path: str | None = None
        try:
            path = write_generated(
                root, manifest, path=file.requested_path, kind=file.kind, title=file.title,
                body=body, model=file.model, sources=file.sources,
                source_hash=file.source_hash, extra=dict(file.extra), generated=generated,
            )
        except EditedFileError:
            kept.add(file.requested_path)
            failed.add(file.identity)
        except (ArchivistError, OSError) as exc:
            errors.append(WriteProblem(path=file.requested_path, message=str(exc)[:500]))
            failed.add(file.identity)
        finally:
            for entry in hidden:
                if entry.path != path:
                    manifest.record(entry)
        if path is None:
            continue
        written.append(path)
        actual[file.identity] = path
        if path != file.requested_path:
            moved[file.identity] = (file.requested_path, path)

    for stale_path in plan.stale_owned_paths:
        entry = manifest.get(stale_path)
        if entry is None:
            continue
        if stale_path in actual.values():
            continue  # reused by this write
        try:
            if not _still_ours(root_path, entry):
                kept.add(stale_path)
                continue
            remove_generated(root, manifest, stale_path)
            removed.append(stale_path)
        except (ArchivistError, OSError) as exc:
            errors.append(WriteProblem(path=stale_path, message=str(exc)[:500]))

    # State with actual paths; aliases baselines only for files actually written.
    entities = tuple(
        s.model_copy(update={"path": actual.get(s.identity, s.path)}) for s in plan.state.entities
    )
    previous_baselines = {b.path: b for b in plan.previous.aliases}
    planned_aliases = {f.requested_path: f.identity for f in plan.files if f.kind == "aliases"}
    aliases: list[SavedAliases] = []
    for base in plan.state.aliases:
        identity = planned_aliases.get(base.path)
        if identity is None:
            aliases.append(base)
        elif identity in failed:
            if base.path in previous_baselines:
                aliases.append(previous_baselines[base.path])
        else:
            aliases.append(base.model_copy(update={"path": actual[identity]}))
    state = WriterState(
        entities=entities,
        folders=plan.state.folders,
        aliases=tuple(sorted(aliases, key=lambda b: b.path)),
    )
    report = WriteReport(
        written=tuple(sorted(written)),
        removed=tuple(sorted(removed)),
        kept_edited=tuple(sorted(kept)),
        pending_aliases=plan.pending_aliases,
        errors=tuple(errors),
        state=state,
    )
    if store is not None:
        store.writer_state = state
    return report
