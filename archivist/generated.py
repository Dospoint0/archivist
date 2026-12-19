"""Generated-file helper (docs/contracts/generated.md).

Renders the shared layout of every app-owned Markdown file (YAML header, D58
warning, title, body; common.md P-5), writes it atomically under the notes
root with the D60 naming rule, and records it in the manifest (D15, P-7).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import pathlib
import re
import secrets
import stat
import unicodedata
from collections.abc import Callable, Collection, Mapping
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import get_args

from archivist.errors import ArchivistError, EditedFileError
from archivist.scan import CorrectionState, Manifest, ManifestEntry, ManifestKind, hash_file

__all__ = ["WARNING", "remove_generated", "render_generated", "write_generated"]

WARNING = (
    "<!-- App-owned file. You may correct it; your corrections are kept, "
    "but the app may rewrite other parts. -->"
)

_KINDS: frozenset[str] = frozenset(get_args(ManifestKind))
_FIXED_KEYS = frozenset({"archivist", "source", "source_hash", "model", "generated"})
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")

# Characters that start a YAML indicator and so cannot begin a plain scalar.
_INDICATORS = frozenset("-?:,[]{}#&*!|>'\"%@`")

# Plain scalars that a YAML 1.1 or 1.2 parser would not read as a string.
_SPECIAL_RE = re.compile(
    r"""(?ix)
    (?: y|yes|n|no|true|false|on|off            # bool
      | null|~                                  # null
      | = | <<                                  # value / merge keys
      | [-+]?[0-9_]+                            # decimal int (P-57)
      | [-+]?0[0-7_]+ | [-+]?0o[0-7_]+          # octal
      | [-+]?0b[01_]+ | [-+]?0x[0-9a-f_]+       # binary, hex
      | [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+(?:\.[0-9_]*)?    # sexagesimal
      | [-+]?(?:[0-9][0-9_]*)?\.[0-9_]*(?:e[-+]?[0-9]+)?    # float
      | [-+]?[0-9][0-9_]*e[-+]?[0-9]+                       # 1e3
      | [-+]?\.inf | \.nan
      | [0-9]{4}-[0-9]{1,2}-[0-9]{1,2}          # date / timestamp
        (?:(?:t|[ \t]+)[0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]*)?
           (?:[ \t]*(?:z|[-+][0-9]{1,2}(?::[0-9]{2})?))?)?
    )
    """
)


def _yaml_unsafe_char(ch: str) -> bool:
    """True for characters YAML cannot hold raw in a scalar, or that break lines."""
    cp = ord(ch)
    return (
        cp < 0x20
        or 0x7F <= cp <= 0x9F
        or cp in (0x2028, 0x2029, 0xFEFF, 0xFFFE, 0xFFFF)
        or 0xD800 <= cp <= 0xDFFF
    )


def _needs_quotes(value: str) -> bool:
    return (
        value == ""
        or value != value.strip()
        or ": " in value
        or " #" in value
        or value.endswith(":")
        or value[0] in _INDICATORS
        or any(_yaml_unsafe_char(ch) for ch in value)
        or _SPECIAL_RE.fullmatch(value) is not None
    )


def _quote(value: str) -> str:
    """JSON-style double-quoted string; YAML-unprintable characters escaped."""
    text = json.dumps(value, ensure_ascii=False)
    return "".join(f"\\u{ord(ch):04x}" if _yaml_unsafe_char(ch) else ch for ch in text)


def _scalar(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    return _quote(value) if _needs_quotes(value) else value


def _lf(value: object) -> object:
    """CRLF and lone CR become LF (P-50); non-strings pass through for type checks."""
    if isinstance(value, str):
        return value.replace("\r\n", "\n").replace("\r", "\n")
    return value


def _check_kind(kind: object) -> None:
    if kind not in _KINDS:
        raise ArchivistError(f"unknown generated-file kind: {kind!r}")


def _timestamp(value: datetime) -> str:
    if not isinstance(value, datetime):
        raise TypeError(f"generated must be a datetime, got {type(value).__name__}")
    if value.tzinfo is not None and value.utcoffset() is not None:
        value = value.astimezone(UTC)
    return (
        f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
        f"T{value.hour:02d}:{value.minute:02d}:{value.second:02d}Z"
    )


def render_generated(
    *,
    kind: ManifestKind,
    title: str,
    body: str,
    model: str,
    generated: datetime,
    source: str | None = None,
    source_hash: str | None = None,
    extra: Mapping[str, str | tuple[str, ...]] = {},
    comment: str = WARNING,
) -> str:
    """The exact text of a generated file (common.md layout, P-34)."""
    _check_kind(kind)
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, got {type(title).__name__}")
    if not isinstance(body, str):
        raise TypeError(f"body must be a str, got {type(body).__name__}")
    if any(ch in title for ch in "\r\n\x85\u2028\u2029"):
        raise ArchivistError(f"title must be a single line: {title!r}")
    if not re.fullmatch(r"<!-- [^\r\n\x85\u2028\u2029]* -->", comment):
        raise ArchivistError("generated file comment must be a single HTML comment line")
    if kind == "companion":
        if source is None or source_hash is None:
            raise ArchivistError("a companion needs both source and source_hash")
    elif source is not None or source_hash is not None:
        raise ArchivistError(f"source and source_hash are only for companions, not {kind!r}")

    lines = ["---", f"archivist: {kind}"]
    if source is not None:
        lines.append(f"source: {_scalar(source, 'source')}")
    if source_hash is not None:
        lines.append(f"source_hash: {_scalar(source_hash, 'source_hash')}")
    lines.append(f"model: {_scalar(model, 'model')}")
    for key, value in extra.items():
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            raise ArchivistError(f"invalid header key: {key!r}")
        if key in _FIXED_KEYS or _SPECIAL_RE.fullmatch(key):
            raise ArchivistError(f"header key not allowed in extra: {key!r}")
        if isinstance(value, tuple):
            if not value:
                lines.append(f"{key}: []")
            else:
                lines.append(f"{key}:")
                lines.extend(f"  - {_scalar(_lf(item), key)}" for item in value)
        elif isinstance(value, str):
            lines.append(f"{key}: {_scalar(_lf(value), key)}")
        else:
            raise TypeError(
                f"extra[{key!r}] must be a str or a tuple of str, got {type(value).__name__}"
            )
    lines.append(f"generated: {_timestamp(generated)}")
    lines += ["---", comment, "", f"# {title}"]

    text = body.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    if text:
        lines += ["", text]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- paths


_WINDOWS_ILLEGAL = frozenset('\\:<>"|?*')
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def _bad_component(part: str) -> bool:
    """Portable-name rules (P-56): Windows-illegal characters, trailing space/dot, reserved."""
    return (
        any(ch in _WINDOWS_ILLEGAL or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in part)
        or part.endswith((" ", "."))
        or part.split(".", 1)[0].upper() in _RESERVED
    )


def _check_relative(path: object, *, allow_posix_backslash: bool = False) -> str:
    """NFC vault-relative `/` path with no way out of root (common.md P-3)."""
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    path = unicodedata.normalize("NFC", path)
    if (
        path == ""
        or "\0" in path
        or ("\\" in path and not (allow_posix_backslash and os.name == "posix"))
        or path.startswith("/")
        or any(p in ("", ".", "..") for p in path.split("/"))
    ):
        raise ArchivistError(f"not a normalised vault-relative path: {path!r}")
    return path


def _check_path(path: object, *, existing_parent: bool = False) -> str:
    """NFC vault-relative `/` path of a generated Markdown file (common.md P-3, P-52, P-56)."""
    path = _check_relative(path, allow_posix_backslash=existing_parent)
    parts = path.split("/")
    if any(_bad_component(p) for p in (parts[-1:] if existing_parent else parts)):
        raise ArchivistError(f"path is not portable (Windows-illegal name): {path!r}")
    if ".archivist" in parts:
        raise ArchivistError(f"generated files may not be written in .archivist/: {path!r}")
    if not path.endswith(".md") or parts[-1] == ".md":
        raise ArchivistError(f"generated file name must end in .md: {path!r}")
    return path


def _check_root(root: str | os.PathLike, manifest: Manifest) -> pathlib.Path:
    if not isinstance(manifest, Manifest):
        raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
    root_path = pathlib.Path(os.fsdecode(os.fspath(root)))
    if not root_path.is_dir():
        raise ArchivistError(f"notes folder does not exist or is not a folder: {root_path}")
    root_path = root_path.absolute()
    if root_path.resolve() != manifest.root.resolve():
        raise ArchivistError(
            f"manifest belongs to {manifest.root}, not to the notes folder {root_path}"
        )
    return root_path


def _is_link(path: pathlib.Path) -> bool:
    """Symlink or NTFS junction (D57, P-56)."""
    return path.is_symlink() or path.is_junction()


def _check_bound_root(root: pathlib.Path, identity: tuple[int, int]) -> None:
    """The exact physical root must still be the same real directory."""
    try:
        st = root.stat(follow_symlinks=False)
        same = (
            (st.st_dev, st.st_ino) == identity and stat.S_ISDIR(st.st_mode)
            and not _is_link(root) and root.resolve(strict=True) == root
        )
    except (OSError, RuntimeError):
        same = False
    if not same:
        raise ArchivistError(f"notes root changed since Writers snapshot: {root}")


def _linked_folder(root: pathlib.Path, folder_parts: list[str]) -> pathlib.Path | None:
    """The first symlinked or junction folder below root on the way, if any."""
    current = root
    for part in folder_parts:
        current = current / part
        if _is_link(current):
            return current
        if not current.exists():
            return None
    return None


def _check_no_symlinks(root: pathlib.Path, folder_parts: list[str]) -> None:
    """Refuse to go through a symlinked folder below root (nothing outside root)."""
    linked = _linked_folder(root, folder_parts)
    if linked is not None:
        raise ArchivistError(f"refusing to follow a symlinked folder: {linked}")


def _fold(name: str) -> str:
    """Comparison key that ignores Unicode form and case."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", name).casefold())


def _exact_match(names: object, name: str) -> str | None:
    """How `name` occurs among the on-disk `names` of a folder (P-55).

    "exact": that exact name exists (always wins); "lookalike": only a name that
    differs by Unicode form or case exists (someone else's file); None: neither.
    """
    names = list(names)  # type: ignore[call-overload]
    if name in names:
        return "exact"
    key = _fold(name)
    if any(_fold(other) == key for other in names):
        return "lookalike"
    return None


def _listdir(folder: pathlib.Path) -> list[str]:
    try:
        return os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _existing_parent_parts(path: str, physical: str) -> list[str]:
    """Validate a physical spelling of the logical parent, without NFC conversion."""
    if not physical and "/" not in path:
        return []
    if _check_relative(physical, allow_posix_backslash=True) != path.rpartition("/")[0]:
        raise ArchivistError(f"existing parent does not match generated path: {physical!r}")
    parts = physical.split("/")
    if any(pathlib.PurePath(part).anchor for part in parts):
        raise ArchivistError(f"not a relative parent: {physical!r}")
    return parts


def _check_existing_parent(root: pathlib.Path, parts: list[str]) -> None:
    """Physical parents must still be exact real folders; never create them."""
    current = root
    for part in parts:
        if part not in _listdir(current):
            raise ArchivistError(f"generated file parent no longer exists: {current / part}")
        current = current / part
        if _is_link(current) or not current.is_dir():
            raise ArchivistError(f"generated file parent is not a real folder: {current}")


def _state(folder: pathlib.Path, name: str) -> str | None:
    """`_exact_match` on the live folder; a filesystem-level hit (case-insensitive) is a lookalike."""
    match = _exact_match(_listdir(folder), name)
    if match is None and os.path.lexists(folder / name):
        return "lookalike"
    return match


def _fingerprint(path: pathlib.Path) -> tuple[object, ...] | None:
    """Identity of whatever sits at `path`: type, inode and, for files, content hash."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    digest = hash_file(path) if stat.S_ISREG(st.st_mode) else None
    return (stat.S_IFMT(st.st_mode), st.st_dev, st.st_ino, digest)


def _ladder_positions(manifest: Manifest, prefix: str, name: str) -> list[int]:
    """Underscore counts k for which `prefix + "_"*k + name` is in the manifest, ascending."""
    positions = []
    for found in manifest.entries():
        if not found.path.startswith(prefix):
            continue
        rest = found.path[len(prefix) :]
        if "/" in rest or not rest.endswith(name):
            continue
        head = rest[: len(rest) - len(name)]
        if head == "_" * len(head):
            positions.append(len(head))
    return sorted(positions)


def _without_generated_line(text: str) -> list[str]:
    """Lines of `text` minus the header's `generated:` line."""
    lines = text.split("\n")
    if not lines or lines[0] != "---":
        return lines
    for i in range(1, len(lines)):
        if lines[i] == "---":
            break
        if lines[i].startswith("generated:"):
            return lines[:i] + lines[i + 1 :]
    return lines


def _same_apart_from_generated(file: pathlib.Path, new_text: str) -> bool:
    try:
        old_text = file.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return _without_generated_line(old_text) == _without_generated_line(new_text)


class _TempFile:
    """The rendered bytes in a hidden temp file in the target folder (P-38)."""

    def __init__(self, folder: pathlib.Path, data: bytes) -> None:
        self.data = data
        while True:
            self.path = folder / f".archivist-{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                break
            except FileExistsError:
                continue
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            self.discard()
            raise

    def publish_new(self, target: pathlib.Path) -> bool:
        """No-replace publish (P-54). False if something already sits at `target`."""
        try:
            os.link(self.path, target)
        except FileExistsError:
            return False
        except OSError:
            # No hard links on this filesystem: exclusive create keeps no-clobber.
            try:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                return False
            with os.fdopen(fd, "wb") as handle:
                handle.write(self.data)
                handle.flush()
                os.fsync(handle.fileno())
        self.discard()
        return True

    def replace(self, target: pathlib.Path) -> None:
        os.replace(self.path, target)

    def discard(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------- write / remove


def write_generated(
    root: str | os.PathLike,
    manifest: Manifest,
    *,
    path: str,
    kind: ManifestKind,
    title: str,
    body: str,
    model: str,
    sources: tuple[str, ...] = (),
    source_hash: str | None = None,
    extra: Mapping[str, str | tuple[str, ...]] = {},
    generated: datetime | None = None,
    overwrite_edited: bool = False,
    comment: str = WARNING,
    existing_parent: str | None = None,
    root_identity: tuple[int, int] | None = None,
    owned_entries: tuple[ManifestEntry, ...] | None = None,
    reserved_names: Collection[str] = (),
    correction: CorrectionState | None = None,
    accepted_edit: tuple[ManifestEntry, str] | None = None,
) -> str:
    """Write a generated file and record it; returns the actual vault-relative path.

    Writers can pin an existing physical parent and restrict reuse to planned
    manifest entries. Other planned basenames in this folder remain reserved.
    """
    root_path = _check_root(root, manifest)

    def check_root_binding() -> None:
        if root_identity is not None:
            _check_bound_root(root_path, root_identity)

    check_root_binding()
    path = _check_path(path, existing_parent=existing_parent is not None)
    _check_kind(kind)
    if accepted_edit is not None:
        owner, _ = accepted_edit
        if owner.path != path or manifest.get(path) != owner or owner.kind != kind:
            raise EditedFileError(f"correction ownership changed before publication: {path}")
    if not isinstance(sources, tuple):
        raise TypeError(f"sources must be a tuple, got {type(sources).__name__}")

    source = None
    if kind == "companion":
        if not sources:
            raise ArchivistError("a companion needs its source in sources[0]")
        if source_hash is None:
            raise ArchivistError("a companion needs a source_hash")
        source = sources[0].rsplit("/", 1)[-1]
    text = render_generated(
        kind=kind,
        title=title,
        body=body,
        model=model,
        generated=generated if generated is not None else datetime.now(UTC),
        source=source,
        source_hash=source_hash,
        extra=extra,
        comment=comment,
    )
    data = text.encode("utf-8")
    data_hash = "sha256:" + hashlib.sha256(data).hexdigest()
    # Validates `sources` before anything is written.
    ManifestEntry(path=path, kind=kind, hash=data_hash, sources=sources)

    folder_parts = path.split("/")[:-1]
    name = path.split("/")[-1]
    prefix = "/".join(folder_parts) + "/" if folder_parts else ""
    reserved = {_fold(n) for n in reserved_names}
    if existing_parent is not None:
        folder_parts = _existing_parent_parts(path, existing_parent)
        _check_existing_parent(root_path, folder_parts)
    else:
        _check_no_symlinks(root_path, folder_parts)
    folder = root_path.joinpath(*folder_parts)
    if folder.exists() and not folder.is_dir():
        raise ArchivistError(f"not a folder: {folder}")

    def ours(found: ManifestEntry) -> bool:
        if owned_entries is not None and found not in owned_entries:
            return False
        if found.kind != kind:
            return False
        return kind != "companion" or found.sources[:1] == sources[:1]

    taken: set[str] = set()  # names found held by someone else during this call
    temp: _TempFile | None = None

    def temp_file() -> _TempFile:
        nonlocal temp
        if temp is None:
            check_root_binding()
            if existing_parent is None:
                folder.mkdir(parents=True, exist_ok=True)
                _check_no_symlinks(root_path, folder_parts)
            else:
                _check_existing_parent(root_path, folder_parts)
            temp = _TempFile(folder, data)
        return temp

    try:
        while True:
            check_root_binding()
            # D60 / P-36r: reuse our own name anywhere on the ladder; else the first free one.
            entry: ManifestEntry | None = None
            for underscores in _ladder_positions(manifest, prefix, name):
                candidate = "_" * underscores + name
                found = manifest.get(prefix + candidate)
                if candidate not in taken and found is not None and ours(found):
                    entry = found
                    break
            else:
                underscores = 0
                while True:
                    candidate = "_" * underscores + name
                    if existing_parent is not None and len(candidate.encode("utf-8")) > 255:
                        raise ArchivistError(f"no portable generated filename left for: {path!r}")
                    if (
                        candidate not in taken
                        and (candidate == name or _fold(candidate) not in reserved)
                        and manifest.get(prefix + candidate) is None
                        and _state(folder, candidate) is None
                    ):
                        break
                    underscores += 1
            actual = prefix + candidate
            target = folder / candidate
            prior = entry.correction if entry is not None else None
            metadata = correction
            if metadata is not None:
                metadata = metadata.model_copy(update={"last_accepted_hash": data_hash})
            elif accepted_edit is not None and prior is not None:
                # A converter may publish newer media before Writers runs; retain
                # existing rules and the exact edit observation it advanced from.
                metadata = prior.model_copy(update={"last_accepted_hash": accepted_edit[1]})
            elif prior is not None:
                metadata = prior
            new_entry = ManifestEntry(
                path=actual, kind=kind, hash=data_hash, sources=sources, correction=metadata,
            )

            def held_by_user() -> None:
                # P-55 / P-59: the name now holds someone else's file; it is taken, and
                # an old entry for it is dropped so the user's file is no longer "generated".
                if accepted_edit is not None:
                    raise EditedFileError(f"accepted correction changed before publication: {path}")
                taken.add(candidate)
                if entry is not None and manifest.get(actual) == entry:
                    manifest.remove(actual)

            state = _state(folder, candidate) if entry is not None else None
            if entry is not None and prior is not None and prior.user_managed_aliases:
                raise EditedFileError(f"user-managed aliases are never rewritten: {actual}")
            if accepted_edit is not None and (entry != accepted_edit[0] or state != "exact"):
                raise EditedFileError(f"accepted correction changed before publication: {path}")
            if state == "lookalike":
                held_by_user()
                continue
            if state == "exact":
                before = _fingerprint(target)
                if before is None:
                    continue  # vanished meanwhile; look again
                if before[0] != stat.S_IFREG or target.is_junction():
                    held_by_user()  # an occupied name, not an edited regular generated file
                    continue
                if accepted_edit is not None and before[3] != accepted_edit[1]:
                    raise EditedFileError(f"accepted correction changed before publication: {path}")
                if before[3] != entry.hash and accepted_edit is None and not overwrite_edited:
                    raise EditedFileError(f"generated file was corrected by the user: {actual}")
                if (before[3] == entry.hash or accepted_edit is not None) and _same_apart_from_generated(target, text):
                    check_root_binding()
                    if manifest.get(actual) != entry:
                        continue
                    if accepted_edit is not None:
                        check_root_binding()
                        if _fingerprint(target) != before:
                            raise EditedFileError(f"accepted correction changed before publication: {path}")
                    unchanged_metadata = metadata
                    if correction is not None:
                        unchanged_metadata = correction.model_copy(update={"last_accepted_hash": before[3]})
                    unchanged = new_entry.model_copy(update={"hash": before[3], "correction": unchanged_metadata})
                    if unchanged != entry:
                        manifest.record(unchanged)
                    return actual
                tmp = temp_file()
                check_root_binding()
                if existing_parent is not None:
                    _check_existing_parent(root_path, folder_parts)
                # P-54: re-check right before replacing; a change means someone else's file.
                now = _fingerprint(target) if _state(folder, candidate) == "exact" else None
                if now != before:
                    if accepted_edit is not None:
                        raise EditedFileError(f"accepted correction changed before publication: {path}")
                    if now is not None or _state(folder, candidate) is not None:
                        held_by_user()
                    continue  # vanished files are simply written again
                if manifest.get(actual) != entry:
                    continue
                tmp.replace(target)
                temp = None
            else:
                tmp = temp_file()
                check_root_binding()
                if existing_parent is not None:
                    _check_existing_parent(root_path, folder_parts)
                if manifest.get(actual) != entry:
                    continue
                if not tmp.publish_new(target):
                    held_by_user()
                    continue
                temp = None
            manifest.record(new_entry)
            return actual
    finally:
        if temp is not None:
            temp.discard()


_ABSENT = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


def _stat_key(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _unlink_verified(
    entry: ManifestEntry,
    *,
    exact: Callable[[], bool],
    get_stat: Callable[[], os.stat_result],
    open_file: Callable[[], int],
    unlink: Callable[[], None],
    still_owned: Callable[[], bool],
) -> None:
    """Check the manifest hash and still-exact directory entry immediately before unlinking."""
    try:
        if not exact():
            return  # absent or a lookalike: never make a later unlink attempt
        before = get_stat()
        if not stat.S_ISREG(before.st_mode):
            return
        fd = open_file()
    except OSError as exc:
        if exc.errno in _ABSENT:
            return
        raise
    with os.fdopen(fd, "rb") as handle:
        key = _stat_key(before)
        if _stat_key(os.fstat(fd)) != key:
            raise EditedFileError(f"generated file changed before stale cleanup: {entry.path}")
        digest = "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != entry.hash or _stat_key(os.fstat(fd)) != key:
            raise EditedFileError(f"generated file changed before stale cleanup: {entry.path}")
        if os.name == "nt":
            handle.close()  # Windows may refuse unlink while the file handle is open
        try:
            if exact() and _stat_key(get_stat()) == key and still_owned():
                unlink()
                return
        except FileNotFoundError:
            return
        raise EditedFileError(f"generated file changed before stale cleanup: {entry.path}")


def _remove_owned(
    root: pathlib.Path, parts: list[str], entry: ManifestEntry, identity: tuple[int, int],
    still_owned: Callable[[], bool],
) -> None:
    """Remove a verified stale output, anchoring to no-follow directory FDs on POSIX."""
    _check_bound_root(root, identity)
    folders, name = parts[:-1], parts[-1]
    if os.name == "posix" and hasattr(os, "O_NOFOLLOW"):
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as stack:
            fd = os.open(root, flags)
            stack.callback(os.close, fd)
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != identity:
                raise ArchivistError(f"notes root changed since Writers snapshot: {root}")
            ancestry: list[tuple[int, str, tuple[int, int]]] = []
            try:
                for part in folders:
                    if part not in os.listdir(fd):
                        return
                    parent_fd = fd
                    fd = os.open(part, flags, dir_fd=parent_fd)
                    stack.callback(os.close, fd)
                    child = os.fstat(fd)
                    ancestry.append((parent_fd, part, (child.st_dev, child.st_ino)))
            except OSError as exc:
                if exc.errno in _ABSENT:
                    return
                raise
            def exact_anchored() -> bool:
                _check_bound_root(root, identity)
                for parent_fd, part, child_id in ancestry:
                    if part not in os.listdir(parent_fd):
                        return False
                    child = os.stat(part, dir_fd=parent_fd, follow_symlinks=False)
                    if (child.st_dev, child.st_ino) != child_id:
                        return False
                return name in os.listdir(fd)

            _unlink_verified(
                entry, exact=exact_anchored,
                get_stat=lambda: os.stat(name, dir_fd=fd, follow_symlinks=False),
                open_file=lambda: os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd),
                unlink=lambda: os.unlink(name, dir_fd=fd), still_owned=still_owned,
            )
        return

    folder = root.joinpath(*folders)
    target = folder / name

    def exact_path() -> bool:
        _check_bound_root(root, identity)
        try:
            _check_existing_parent(root, folders)
        except ArchivistError:
            return False
        return name in _listdir(folder) and not _is_link(target)

    _unlink_verified(
        entry, exact=exact_path, get_stat=target.lstat,
        open_file=lambda: os.open(target, os.O_RDONLY | getattr(os, "O_BINARY", 0)),
        unlink=target.unlink, still_owned=still_owned,
    )


def remove_generated(
    root: str | os.PathLike, manifest: Manifest, path: str, *,
    existing_parent: str | None = None,
    expected_entry: ManifestEntry | None = None,
    root_identity: tuple[int, int] | None = None,
    accepted_edit: tuple[ManifestEntry, str] | None = None,
) -> None:
    """Drop an owned entry; Writers can require exact identity and hash before unlinking."""
    root_path = _check_root(root, manifest)
    path = _check_relative(path, allow_posix_backslash=existing_parent is not None)
    current = manifest.get(path)
    if current is None:
        _check_path(path)  # P-60: the full rules apply only to paths not yet recorded
        raise ArchivistError(f"not a generated file in the manifest: {path!r}")
    if current.correction is not None and current.correction.user_managed_aliases:
        raise EditedFileError(f"user-managed aliases are never removed: {path}")
    parts = path.split("/")
    if expected_entry is not None:
        if current != expected_entry or existing_parent is None or root_identity is None:
            raise ArchivistError(f"stale ownership changed or was not verified: {path!r}")
        folders = _existing_parent_parts(path, existing_parent)
        verified = current
        if accepted_edit is not None:
            if accepted_edit[0] != current:
                raise EditedFileError(f"correction ownership changed before cleanup: {path}")
            verified = current.model_copy(update={"hash": accepted_edit[1]})
        _remove_owned(
            root_path, [*folders, parts[-1]], verified, root_identity,
            still_owned=lambda: manifest.get(path) == current,
        )
        if manifest.get(path) == current:
            manifest.remove(path)
        return
    if existing_parent is not None:
        folders = _existing_parent_parts(path, existing_parent)
        try:
            _check_existing_parent(root_path, folders)
        except ArchivistError:
            manifest.remove(path)
            return
        parts = [*folders, parts[-1]]
    if _linked_folder(root_path, parts[:-1]) is None:
        folder = root_path.joinpath(*parts[:-1])
        target = folder / parts[-1]
        if _state(folder, parts[-1]) == "exact":
            try:
                is_file = stat.S_ISREG(os.lstat(target).st_mode)
            except FileNotFoundError:
                is_file = False
            if is_file:
                target.unlink()
    manifest.remove(path)
