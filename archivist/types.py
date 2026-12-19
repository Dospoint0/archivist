"""Shared typed objects (docs/contracts/types.md).

Immutable pydantic v2 models passed between the in-memory stages: extraction,
Summarizer, writers, index, search, answer, verify, engine and CLI (D47, D48,
D51). Every model is strict, frozen and forbids extra fields (common.md P-1),
so a missing, extra or wrong-typed field raises `pydantic.ValidationError`.
"""

from __future__ import annotations

import datetime
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

__all__ = [
    "Answer",
    "Citation",
    "Claim",
    "DraftAnswer",
    "Entity",
    "ExtractionResult",
    "Fact",
    "Location",
    "Passage",
]

_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")

_TIMESTAMP_RE = re.compile(r"([0-9]{2}):([0-9]{2}):([0-9]{2})")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _check_file(path: str) -> str:
    """NFC-normalise a vault-relative `/` file path and reject malformed ones (P-3).

    A file path is never the notes root, so the empty string is rejected too.
    """
    path = unicodedata.normalize("NFC", path)
    if path == "":
        raise ValueError("file path must not be empty")
    if "\0" in path:
        raise ValueError(f"file path contains a NUL byte: {path!r}")
    if path.startswith("/") or any(p in ("", ".", "..") for p in path.split("/")):
        raise ValueError(f"not a normalised vault-relative path: {path!r}")
    return path


class Location(BaseModel):
    """Where in a file a passage or quote sits (D38, D48; P-61).

    At most one of `heading`, `page`, `timestamp` is set; none set means the
    start of the file / text before any heading.
    """

    model_config = _MODEL_CONFIG

    heading: str | None = None
    page: int | None = None
    timestamp: str | None = None

    @field_validator("page")
    @classmethod
    def _valid_page(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError(f"page must be >= 1 (1-based physical page), got {value}")
        return value

    @field_validator("timestamp")
    @classmethod
    def _valid_timestamp(cls, value: str | None) -> str | None:
        if value is None:
            return value
        match = _TIMESTAMP_RE.fullmatch(value)
        if match is None:
            raise ValueError(f"timestamp must be 'HH:MM:SS', got {value!r}")
        if int(match.group(2)) >= 60 or int(match.group(3)) >= 60:
            raise ValueError(f"timestamp minutes and seconds must be < 60, got {value!r}")
        return value

    @model_validator(mode="after")
    def _at_most_one(self) -> Location:
        given = [
            name
            for name in ("heading", "page", "timestamp")
            if getattr(self, name) is not None
        ]
        if len(given) > 1:
            raise ValueError(
                f"at most one of heading, page, timestamp may be set, got {given}"
            )
        return self


class Citation(BaseModel):
    """A file and the location inside it (P-62)."""

    model_config = _MODEL_CONFIG

    file: str
    location: Location

    @field_validator("file")
    @classmethod
    def _valid_file(cls, value: str) -> str:
        return _check_file(value)


class Passage(BaseModel):
    """A retrieved chunk of an indexed file (D48)."""

    model_config = _MODEL_CONFIG

    file: str
    location: Location
    text: str
    score: float

    @field_validator("file")
    @classmethod
    def _valid_file(cls, value: str) -> str:
        return _check_file(value)


class Claim(BaseModel):
    """A cited excerpt (text equals quote) or a supported drafted sentence (D48)."""

    model_config = _MODEL_CONFIG

    text: str
    quote: str
    source: Citation


class DraftAnswer(BaseModel):
    """Output of Answer, before verification (P-63)."""

    model_config = _MODEL_CONFIG

    summary: str
    claims: tuple[Claim, ...]


class Answer(BaseModel):
    """Checked excerpts or output of Verify (D48, S-16)."""

    model_config = _MODEL_CONFIG

    summary: str
    claims: tuple[Claim, ...]
    status: Literal["verified", "partial", "not_found"]
    closest_note: str | None = None

    @field_validator("closest_note")
    @classmethod
    def _valid_closest_note(cls, value: str | None) -> str | None:
        return None if value is None else _check_file(value)

    @model_validator(mode="after")
    def _closest_note_only_when_not_found(self) -> Answer:
        if self.closest_note is not None and self.status != "not_found":
            raise ValueError(
                "closest_note may be set only when status is 'not_found', "
                f"got status {self.status!r}"
            )
        return self


class Entity(BaseModel):
    """A named thing found in the notes (D88, D91; P-64)."""

    model_config = _MODEL_CONFIG

    name: str
    type: str
    aliases: tuple[str, ...] = ()


class Fact(BaseModel):
    """One dated, sourced fact or mention of an entity (D19, D89, D90; P-65)."""

    model_config = _MODEL_CONFIG

    entity: str
    kind: Literal["fact", "mention"]
    text: str
    quote: str
    source: Citation
    date: str
    position: int

    @field_validator("date")
    @classmethod
    def _valid_date(cls, value: str) -> str:
        if _DATE_RE.fullmatch(value) is None:
            raise ValueError(f"date must be 'YYYY-MM-DD', got {value!r}")
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"date is not a valid calendar date: {value!r}") from None
        return value

    @field_validator("position")
    @classmethod
    def _valid_position(cls, value: int) -> int:
        if value < 0:
            raise ValueError(f"position must be >= 0, got {value}")
        return value


class ExtractionResult(BaseModel):
    """Entities and facts extracted from one note or companion (P-66)."""

    model_config = _MODEL_CONFIG

    file: str
    entities: tuple[Entity, ...]
    facts: tuple[Fact, ...]

    @field_validator("file")
    @classmethod
    def _valid_file(cls, value: str) -> str:
        return _check_file(value)
