"""PDF text converter: text-layer extraction with PyMuPDF (D62, docs/contracts/pdf.md).

Reads the PDF only; this module writes no files (P-23).
"""

import os
import re
import threading
import unicodedata

import pymupdf

from archivist.convert import ConvertedText
from archivist.errors import ConversionError

# Pages with fewer non-whitespace characters than this have no usable text layer (P-20).
MIN_TEXT_CHARS = 20

# PyMuPDF's default text flags, minus ligature preservation, so "ﬁ" comes out as "fi"
# (P-19: ligatures expanded).
_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES

_BLANK_RUNS = re.compile(r"\n{3,}")

# Longest MuPDF warning text included in a ConversionError message (P-44).
MAX_WARNING_CHARS = 500

# PyMuPDF is not thread-safe and its warning buffer is process-wide: all PyMuPDF work
# in this module runs under this lock (P-43).
_LOCK = threading.Lock()

# MuPDF would print "MuPDF error: ..." lines to stdout; conversions must be silent.
# Messages still go to the warning buffer read below (P-42). Process-wide setting.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


def convert_pdf(path: str | os.PathLike) -> ConvertedText:
    """Extract the text layer of the PDF at `path`, one `## Page N` section per page."""
    name = os.fspath(path)
    pages = _extract_pages(name)

    blocks: list[str] = []
    without_text: list[int] = []
    for number, text in enumerate(pages, start=1):
        if sum(1 for ch in text if not ch.isspace()) < MIN_TEXT_CHARS:
            without_text.append(number)
        blocks.append(f"## Page {number}\n\n{text}" if text else f"## Page {number}")

    return ConvertedText(
        body="\n\n".join(blocks) + "\n",
        model=f"PyMuPDF {pymupdf.VersionBind}",
        pages_without_text=tuple(without_text),
    )


def _extract_pages(name: str) -> list[str]:
    """Return the normalised text of every page, or raise ConversionError."""
    with _LOCK:
        raw = _read_pages(name)
    return [_normalise(text) for text in raw]


def _read_pages(name: str) -> list[str]:
    """Return the raw text of every page; the caller holds _LOCK."""
    try:
        doc = pymupdf.open(name, filetype="pdf")
    except Exception as exc:  # missing, unreadable, empty or non-PDF file
        raise ConversionError(f"Cannot open PDF {name!r}: {exc}") from exc

    with doc:
        if not doc.is_pdf:  # e.g. an image file opened despite filetype="pdf"
            raise ConversionError(f"Not a PDF file: {name!r}")
        if doc.needs_pass:
            raise ConversionError(f"PDF is password-protected: {name!r}")
        if doc.page_count == 0:
            raise ConversionError(f"PDF has no pages: {name!r}")

        pymupdf.TOOLS.mupdf_warnings(reset=True)  # clear messages from opening
        try:
            raw = [
                page.get_text("text", sort=True, flags=_TEXT_FLAGS) for page in doc
            ]
        except Exception as exc:
            raise ConversionError(f"Cannot read PDF {name!r}: {exc}") from exc
        problems = pymupdf.TOOLS.mupdf_warnings(reset=True)
        # A repaired file whose pages then fail to load is damaged (e.g. truncated);
        # its text would be silently incomplete.
        if doc.is_repaired and problems:
            problems = problems[:MAX_WARNING_CHARS]
            raise ConversionError(f"PDF is corrupt: {name!r}: {problems}")

    return raw


def _normalise(text: str) -> str:
    """Apply the P-19 clean-up to one page's text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "").replace("\x00", "")
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _BLANK_RUNS.sub("\n\n", text)
    return text.strip("\n")
