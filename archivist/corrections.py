"""Pure D58 classification for files whose ownership the caller has verified.

This module never reads files, publishes content or acknowledges hashes. The
caller must revalidate the observed bytes and persist only after reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

from archivist.extraction import ExcludedAssociation
from archivist.facts import AliasRow
from archivist.generated import WARNING
from archivist.scan import (
    CorrectionRemoval,
    CorrectionReplacement,
    CorrectionState,
    ManifestKind,
)

__all__ = ["CorrectionEdit", "apply_replacements", "classify_edit", "exclusions_for"]

_TextSection = Literal["status", "summary", "transcription"]
_ALIAS_COMMENT = "<!-- You may edit this file to correct aliases. -->"
_HEADINGS = {"entity": "## Mentions", "folder_summary": "## Contents", "companion": "## Entities"}
_STATUS = "**Status:** "
_YAML = "tag:yaml.org,2002:"
# Writers' fallback uses a cleaned label and a percent-quoted local target.
# Recognize its shape in the trusted baseline only; never decode the target.
_MARKDOWN_BULLET = re.compile(
    r"- \[[^\[\]\r\n]*\]\(<(?:[a-zA-Z0-9._~/-]|%[0-9A-F]{2})+"
    r"(?:#(?:[a-zA-Z0-9._~-]|%[0-9A-F]{2})+)?>\)"
)


class CorrectionEdit(BaseModel):
    """Uncommitted classification of the observed bytes.

    An issue means keep the original and process none of this edit. Repairs are
    marker names to rebuild from trusted data, not instructions from the file.
    For aliases files, alias_rows is authoritative and removals are a snapshot
    relative to the generated baseline, not additions to previous removals.
    For other kinds, removals and replacements are incremental candidates.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    observed_hash: str
    removals: tuple[CorrectionRemoval, ...] = ()
    replacements: tuple[CorrectionReplacement, ...] = ()
    repairs: tuple[str, ...] = ()
    issue: str | None = None
    alias_rows: tuple[AliasRow, ...] | None = None
    user_managed_aliases: bool = False


class _Unclear(ValueError):
    pass


def _key(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _header(lines: list[str]) -> dict[str, str | tuple[str, ...]]:
    """Read only scalar strings and string lists; no constructors or YAML refs."""
    text = "\n".join(lines)
    try:
        end = 0
        for token in yaml.scan(text, Loader=yaml.SafeLoader):
            if isinstance(token, (yaml.AnchorToken, yaml.AliasToken, yaml.TagToken, yaml.DirectiveToken)):
                raise _Unclear("Unsupported YAML anchors, aliases, tags or directives in frontmatter")
            if text[end:token.start_mark.index].strip():
                raise _Unclear("Frontmatter contains extra comment text")
            end = token.end_mark.index
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise _Unclear("Malformed YAML frontmatter; restore the generated header") from exc
    if not isinstance(node, MappingNode) or node.tag != _YAML + "map":
        raise _Unclear("Frontmatter is not a generated mapping")
    values: dict[str, str | tuple[str, ...]] = {}
    for key, value in node.value:
        if not isinstance(key, ScalarNode) or key.tag != _YAML + "str" or key.value in values:
            raise _Unclear("Invalid or duplicate frontmatter field")
        name = key.value
        if isinstance(value, ScalarNode) and (
            value.tag == _YAML + "str" or name == "generated" and value.tag == _YAML + "timestamp"
        ):
            values[name] = value.value
        elif (isinstance(value, SequenceNode) and value.tag == _YAML + "seq"
              and all(isinstance(item, ScalarNode) and item.tag == _YAML + "str"
                      for item in value.value)):
            values[name] = tuple(item.value for item in value.value)
        else:
            raise _Unclear(f"Invalid value for frontmatter field {name!r}")
    return values


def _unwrap(
    text: str,
    kind: ManifestKind,
    title: str,
    baseline: str,
    expected_header: Mapping[str, str | tuple[str, ...]] | None,
    repairs: list[str],
) -> tuple[str, tuple[str, ...] | None]:
    """Separate the known envelope without consuming unidentified user lines."""
    lines = text.split("\n")
    title_line = f"# {title}"
    comment = _ALIAS_COMMENT if kind == "aliases" else WARNING
    head: dict[str, str | tuple[str, ...]] | None = None
    opening = lines[0] == "---"
    if opening or lines[0].startswith("archivist:"):
        start = int(opening)
        stop = next((i for i in range(start, len(lines))
                     if lines[i] in ("---", comment, title_line)), None)
        if stop is None:
            raise _Unclear("Cannot locate the end of the generated frontmatter")
        closing = lines[stop] == "---"
        raw = lines[start:stop]
        if any(line.lstrip().startswith("#") for line in raw):
            raise _Unclear("Frontmatter has additional comment text")
        # Delimiters may surround a fully deleted header.
        head = _header(raw) if any(line.strip() for line in raw) else {}
        lines = lines[stop + int(closing):]
        if not opening:
            repairs.append("opening frontmatter delimiter")
        if not closing:
            repairs.append("closing frontmatter delimiter")
        required = {"archivist", "generated", "model"}
        if kind == "companion":
            required |= {"source", "source_hash"}
        allowed = required | set(expected_header or ())
        if kind == "entity":
            allowed.add("aliases")
        if head.keys() - allowed:
            raise _Unclear("Frontmatter contains unknown fields; restore the generated header")
        if any(not isinstance(head[key], str) for key in required & head.keys()):
            raise _Unclear("Generated frontmatter fields must be scalar strings")
        if "archivist" in head and head["archivist"] != kind:
            raise _Unclear("Frontmatter kind differs from the owned file's kind")
        if required - head.keys():
            repairs.append("required frontmatter fields")
        if expected_header is not None:
            if any(key in head and head[key] != value for key, value in expected_header.items()
                   if key != "aliases"):
                raise _Unclear("Frontmatter edits differ from the trusted generated metadata")
            if expected_header.keys() - head.keys() - {"aliases"} and not required - head.keys():
                repairs.append("generated frontmatter fields")
    elif next((line for line in lines if line), "") in (comment, title_line):
        repairs.append("frontmatter")
    elif text == baseline:
        repairs.extend(("frontmatter", "generated warning", "generated title"))
        return baseline, None
    else:
        raise _Unclear("Cannot identify the generated header or body safely")

    # Each recognized wrapper line is consumed at its prescribed prefix only.
    i = 0
    while i < len(lines) and lines[i] == "":
        i += 1
    has_comment = i < len(lines) and lines[i] == comment
    if has_comment:
        i += 1
        if i < len(lines) and lines[i] == "":
            i += 1
        else:
            repairs.append("blank line after generated warning")
    else:
        repairs.append("generated warning")
        if i < len(lines) and lines[i].startswith("<!--"):
            raise _Unclear("Unrecognized comment in the generated header")
    if i < len(lines) and lines[i] == title_line:
        i += 1
        if i < len(lines) and lines[i] == "":
            i += 1
        elif i < len(lines):
            repairs.append("blank line after generated title")
    elif i < len(lines) and lines[i].startswith("# "):
        raise _Unclear("Title differs from the trusted generated title")
    else:
        repairs.append("generated title")
        if not has_comment and "\n".join(lines[i:]) != baseline:
            raise _Unclear("Cannot locate edited body without the generated title or warning")
        if i < len(lines) and lines[i] == "" and (
            kind in ("entity", "aliases") or "\n".join(lines[i + 1:]) == baseline
        ):
            i += 1  # separator left behind after deleting the title line
    aliases = None if head is None else head.get("aliases", ())
    if aliases is not None and not isinstance(aliases, tuple):
        raise _Unclear("Entity aliases must be a YAML list of strings")
    return "\n".join(lines[i:]), aliases


def _sections(body: str, heading: str) -> tuple[str, str] | None:
    """Split at the last exact heading line, with generated blank separators."""
    lines = body.split("\n")
    index = next((i for i in reversed(range(len(lines))) if lines[i] == heading), None)
    if index is None:
        return None
    if index and (lines[index - 1] != "" or index == 1):
        raise _Unclear(f"Broken separator before {heading}")
    if index + 1 < len(lines) and lines[index + 1] != "":
        raise _Unclear(f"Broken separator after {heading}")
    return "\n".join(lines[:max(0, index - 1)]), "\n".join(lines[index + 2:])


def _generated_link_bullet(line: str) -> bool:
    return line.startswith("- [[") or _MARKDOWN_BULLET.fullmatch(line) is not None


def _repair_heading(body: str, prefix: str, tail: str, heading: str) -> str:
    """Recover a missing marker only from unchanged generated section contents."""
    left = prefix + "\n\n" if prefix else ""
    right = "\n\n" + tail if tail else ""
    # Remove the marker alone, the complete marker line, or its spare blank.
    if body in (left + right, left + right.removeprefix("\n"),
                (prefix + "\n\n" if prefix and tail else prefix) + tail):
        return prefix
    if tail:
        if body in (tail, "\n" + tail, "\n\n" + tail):
            return ""
        # A deleted heading line leaves three delimiter newlines. Two are the
        # ordinary separator if the user also cleaned up the empty line.
        for separator in ("\n\n\n", "\n\n"):
            if body.endswith(separator + tail):
                candidate = body[:-len(separator + tail)]
                if not candidate.endswith("\n") and not any(
                    line.startswith("## ") for line in candidate.split("\n")
                    if line not in prefix.split("\n")
                ):
                    return candidate
    raise _Unclear(f"Cannot recover {heading}; restore its marker and generated entries")


def _entity_prefix(prefix: str) -> tuple[str, str]:
    first, sep, rest = prefix.partition("\n\n")
    if first == _STATUS.rstrip() or first.startswith(_STATUS):
        if "\n" in first or (sep and not rest):
            raise _Unclear("Entity status must occupy a single status line")
        own = rest
        status = first[len(_STATUS):]
    else:
        status, own = "", prefix
    if own and (not own.startswith("Your note: ") or "\n" in own):
        raise _Unclear("Unrecognized text outside the entity status and Mentions")
    return status, own


def _removed_mentions(
    before: str, after: str, trusted: Mapping[str, CorrectionRemoval]
) -> tuple[CorrectionRemoval, ...]:
    original = before.split("\n") if before else []
    edited = after.split("\n") if after else []
    ordered = iter(original)
    if not all(any(line == candidate for candidate in ordered) for line in edited):
        raise _Unclear("Mentions contain changed, new or reordered entries; only exact deletions are supported")
    counts = Counter(original)
    removed = counts - Counter(edited)
    rules: list[CorrectionRemoval] = []
    for line in removed:
        rule = trusted.get(line)
        if counts[line] != 1 or not line.startswith("- ") or rule is None or rule.section != "mentions":
            raise _Unclear("A deleted Mention does not identify exactly one trusted entry")
        rules.append(rule)
    return tuple(dict.fromkeys(rules))


def _alias_rows(body: str) -> tuple[AliasRow, ...]:
    rows = []
    names: set[str] = set()
    for line in body.split("\n"):
        if not line.strip():
            continue
        if not line.startswith("- "):
            raise _Unclear("Invalid alias row; use '- Name: alias, alias'")
        name, delimiter, aliases = line[2:].partition(":")
        members = tuple(alias.strip() for alias in aliases.split(",")) if aliases.strip() else ()
        if (not delimiter or not name.strip()
                or (members and not aliases.startswith(" "))
                or any(not alias or ":" in alias for alias in members)):
            raise _Unclear("Ambiguous alias delimiters; use '- Name: alias, alias'")
        name = name.strip()
        if _key(name) in names or len(set(map(_key, members))) != len(members):
            raise _Unclear("Duplicate entity row or alias in aliases file")
        names.add(_key(name))
        rows.append(AliasRow(name=name, aliases=members))
    return tuple(rows)


def _alias_removals(
    before: tuple[AliasRow, ...], after: tuple[AliasRow, ...], trusted: Sequence[CorrectionRemoval]
) -> tuple[CorrectionRemoval, ...]:
    remaining = {(_key(row.name), _key(alias)) for row in after for alias in row.aliases}
    indexed: dict[tuple[str, str], list[CorrectionRemoval]] = {}
    for rule in trusted:
        if rule.section == "aliases" and rule.entity and rule.alias:
            pair = (_key(rule.entity), _key(rule.alias))
            indexed.setdefault(pair, []).append(rule)
    removed = []
    for row in before:
        for alias in row.aliases:
            pair = (_key(row.name), _key(alias))
            if pair not in remaining:
                # A source-less rule preserves the pair for the vault-wide
                # merger; only trusted sources may add extraction rules.
                removed.extend(indexed.get(pair) or [CorrectionRemoval(
                    section="aliases", key=json.dumps(pair, ensure_ascii=False),
                    entity=row.name, alias=alias,
                )])
    return tuple(removed)


def classify_edit(
    kind: ManifestKind,
    state: CorrectionState | None,
    edited: bytes,
    *,
    title: str,
    trusted_mentions: Mapping[str, CorrectionRemoval] | None = None,
    trusted_aliases: Sequence[CorrectionRemoval] = (),
    entity_aliases: tuple[str, ...] = (),
    expected_header: Mapping[str, str | tuple[str, ...]] | None = None,
    transcription: bool = False,
    companion_entities: bool = False,
) -> CorrectionEdit:
    """Classify a changed owned file against its last trusted rendered body.

    ``baseline_body`` is body only, not full formatted text. It should match
    the last rendered body (including reapplied corrections, if any). For an
    aliases file it remains the last *generated* baseline, even after repair
    or acceptance. For a converter companion the writer sets ``transcription``
    and tells us if it appended an ``## Entities`` block to the baseline; the
    converter itself may legitimately use that heading. ``entity_aliases``
    is the trusted entity-page frontmatter list. ``expected_header`` can
    additionally verify metadata/declare trusted extra keys.

    Mention keys are exact rendered lines without the terminating newline.
    Alias keys match trusted NFC/casefolded pairs; extraction never receives a
    rule for an inferred or unscoped source. No candidates are returned if any
    part is unresolved. The last accepted hash is not changed by this function.
    """
    digest = "sha256:" + hashlib.sha256(edited).hexdigest()
    repairs: list[str] = []
    try:
        if state is None:
            raise _Unclear("No trusted generated baseline; keep the original for manual reconciliation")
        baseline = state.baseline_body.rstrip("\n")
        if (baseline.startswith("---\n") and "\narchivist:" in baseline
                and (WARNING in baseline or _ALIAS_COMMENT in baseline)):
            raise _Unclear("Trusted baseline must contain only the generated body, not the file header")
        try:
            text = edited.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _Unclear("Edited file is not UTF-8; keep the original bytes") from exc
        if text.startswith("\ufeff"):
            text = text[1:]
            repairs.append("UTF-8 BOM")
        if "\r\n" in text:
            text = text.replace("\r\n", "\n")
            repairs.append("CRLF line endings")
        if "\r" in text or "\x00" in text:
            raise _Unclear("Edited file has unsupported line endings or NUL bytes")
        if not text.endswith("\n"):
            repairs.append("final line ending")
        body, header_aliases = _unwrap(text.removesuffix("\n"), kind, title, baseline, expected_header, repairs)

        rows = None
        removals: tuple[CorrectionRemoval, ...] = ()
        changed_text: tuple[_TextSection, str] | None = None
        if kind == "aliases":
            before, after = baseline, body
            # D100 uses the generated title as the heading; some baselines
            # also carry a separate body heading. Never treat it as a row.
            if before == "# Aliases" or before.startswith("# Aliases\n"):
                before = before.removeprefix("# Aliases").removeprefix("\n")
                if after == "# Aliases" or after.startswith("# Aliases\n"):
                    after = after.removeprefix("# Aliases").removeprefix("\n")
                else:
                    repairs.append("aliases heading")
            rows = _alias_rows(after)
            removals = _alias_removals(_alias_rows(before), rows, trusted_aliases)
        elif kind == "companion" and transcription and not companion_entities:
            if body != baseline:
                changed_text = "transcription", body
        elif kind == "companion" and not baseline:
            if body:
                raise _Unclear("This companion has no generated text section to replace")
        else:
            heading = _HEADINGS[kind]
            parts = _sections(baseline, heading)
            if parts is None:
                raise _Unclear(f"Trusted baseline is missing {heading}")
            original_prefix, original_tail = parts
            if original_tail and not all(
                line.startswith("- ") if kind == "entity" else _generated_link_bullet(line)
                for line in original_tail.split("\n")
            ):
                raise _Unclear(f"Trusted baseline has invalid entries in {heading}")
            observed = _sections(body, heading)
            if observed is None:
                prefix = _repair_heading(body, original_prefix, original_tail, heading)
                tail = original_tail
                repairs.append(heading)
            else:
                prefix, tail = observed
            if kind == "entity":
                old_status, old_own = _entity_prefix(original_prefix)
                status, own = _entity_prefix(prefix)
                if own != old_own:
                    raise _Unclear("The generated 'Your note' links were changed")
                removals = _removed_mentions(original_tail, tail, trusted_mentions or {})
                if status != old_status:
                    changed_text = "status", status
                if header_aliases is not None:
                    if len(set(map(_key, header_aliases))) != len(header_aliases) or any(
                        not alias.strip() for alias in header_aliases
                    ):
                        raise _Unclear("Entity alias list has an empty or duplicate alias")
                    if set(map(_key, header_aliases)) - set(map(_key, entity_aliases)):
                        raise _Unclear("Add or reassign aliases in _aliases.md, not entity frontmatter")
                    removals += _alias_removals(
                        (AliasRow(name=title, aliases=entity_aliases),),
                        (AliasRow(name=title, aliases=header_aliases),), trusted_aliases,
                    )
            else:
                if tail != original_tail or (kind == "companion" and not transcription and prefix):
                    raise _Unclear(f"Generated links in {heading} were changed")
                if prefix != original_prefix:
                    changed_text = ("summary" if kind == "folder_summary" else "transcription", prefix)
        if repairs and removals:
            raise _Unclear("Restore missing structure before deleting Mentions or aliases; no removals were inferred")
        replacements = ()
        if changed_text is not None:
            if state.source_fingerprint is None:
                raise _Unclear("No trusted source fingerprint for the edited text section")
            section, replacement = changed_text
            replacements = (CorrectionReplacement(
                section=section, text=replacement, source_fingerprint=state.source_fingerprint,
            ),)
        return CorrectionEdit(
            observed_hash=digest, removals=removals, replacements=replacements,
            repairs=tuple(repairs), alias_rows=rows, user_managed_aliases=kind == "aliases",
        )
    except _Unclear as exc:
        return CorrectionEdit(
            observed_hash=digest, issue=str(exc),
            user_managed_aliases=kind == "aliases" and bool(state and state.user_managed_aliases),
        )


def apply_replacements(
    state: CorrectionState | None,
    values: Mapping[_TextSection, str],
    *,
    source_fingerprint: str | None,
) -> dict[_TextSection, str]:
    """Override provided generated section texts only for an exact known fingerprint."""
    applied = dict(values)
    if state is not None and source_fingerprint is not None:
        for item in state.replacements:
            if item.source_fingerprint == source_fingerprint and item.section in (
                "status", "summary", "transcription"
            ):
                section: _TextSection = item.section
                if section in applied:
                    applied[section] = item.text
    return applied


def exclusions_for(file: str, removals: Iterable[CorrectionRemoval]) -> tuple[ExcludedAssociation, ...]:
    """Return typed rules only for the exact (NFC-normalized) citable source."""
    file = unicodedata.normalize("NFC", file)
    rules: list[ExcludedAssociation] = []
    for item in removals:
        if item.source != file or not item.entity or item.section not in ("aliases", "mentions"):
            continue
        if item.section == "aliases" and not item.alias:
            continue
        rule = ExcludedAssociation(entity=item.entity, type=item.entity_type, alias=item.alias, quote=item.quote)
        if rule not in rules:
            rules.append(rule)
    return tuple(rules)
