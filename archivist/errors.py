"""Exceptions shared by all Archivist modules (docs/contracts/common.md)."""


class ArchivistError(Exception):
    """Base class for every error raised by Archivist."""


class ManifestError(ArchivistError):
    """The manifest file is unreadable, invalid or of an unknown version."""


class StateError(ArchivistError):
    """The source-state record is unreadable or invalid."""


class ConversionError(ArchivistError):
    """A source file could not be converted to text."""


class EditedFileError(ArchivistError):
    """A generated file was corrected by the user and must not be overwritten blindly."""
