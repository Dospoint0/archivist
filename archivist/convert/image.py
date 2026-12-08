"""Turn raster images and scanned PDF pages into Markdown with an injected model."""

import os
import re
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Protocol

import pymupdf
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

from archivist.convert import ConvertedText
from archivist.convert.pdf import MAX_WARNING_CHARS, _LOCK, _TEXT_FLAGS, _normalise
from archivist.errors import ConversionError


class VisionResult(BaseModel):
    """Visible text and an optional fallback description from the vision model."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    text: str
    description: str = ""


class VisionModel(Protocol):
    model_id: str

    def transcribe(self, image: Image.Image) -> VisionResult: ...


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "TIFF", "BMP", "GIF")
_PAGE_MARKER = re.compile(r"(?:\A|(?<=\n\n))## Page ([1-9][0-9]*)\n(?=\n|\Z)")


def convert_image(path: str | os.PathLike[str], model: VisionModel) -> ConvertedText:
    """Read the first frame of an image and call the vision model once."""
    name = os.fspath(path)
    if os.path.splitext(name)[1].lower() not in _IMAGE_SUFFIXES:
        raise ConversionError(f"Unsupported image format: {name!r}")

    with closing(_load_rgb_image(name)) as image:
        body = _markdown(model.transcribe(image), name)
    return ConvertedText(body=body, model=model.model_id)


def _load_rgb_image(name: str) -> Image.Image:
    try:
        # Pillow opens at frame zero. Work on a detached image so the source file
        # is already closed by the time inference starts.
        with closing(Image.open(name, formats=_IMAGE_FORMATS)) as source:
            with closing(ImageOps.exif_transpose(source)) as oriented:
                if "transparency" not in oriented.info and not any(
                    band in ("A", "a") for band in oriented.getbands()
                ):
                    return oriented.convert("RGB")
                if oriented.mode == "La":  # Premultiplied grayscale alpha in TIFF.
                    with closing(oriented.convert("LA")) as straight:
                        return _composite_on_white(straight)
                return _composite_on_white(oriented)
    except Exception as exc:  # Pillow decoders can raise format-specific errors.
        raise ConversionError(f"Cannot read image {name!r}: {exc}") from exc


def _composite_on_white(source: Image.Image) -> Image.Image:
    with closing(source.convert("RGBA")) as foreground:
        with closing(foreground.getchannel("A")) as alpha:
            background = Image.new("RGB", foreground.size, "white")
            try:
                background.paste(foreground, mask=alpha)
            except BaseException:
                background.close()
                raise
            return background


def _markdown(result: VisionResult, where: str) -> str:
    lines = result.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    if start < end:
        return "\n".join(lines[start:end]) + "\n"

    description = " ".join(result.description.split())
    if not description:
        raise ConversionError(f"Vision model returned no text or description for {where!r}")
    return f"## Description\n\n{description}\n"


def fill_scanned_pages(
    path: str | os.PathLike[str], text: ConvertedText, model: VisionModel, *, dpi: int
) -> ConvertedText:
    """Replace scanned physical page sections, leaving all other text unchanged."""
    pages = text.pages_without_text
    if not pages:
        return text

    name = os.fspath(path)
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ConversionError(f"Invalid render DPI for {name!r}: {dpi!r}")
    if min(pages) < 1 or len(set(pages)) != len(pages):
        raise ConversionError(f"Invalid scanned page list for {name!r}: {pages!r}")

    with _open_pdf(name) as (doc, page_count):
        if max(pages) > page_count:
            raise ConversionError(f"Invalid scanned page list for {name!r}: {pages!r}")
        offsets = _page_offsets(text.body, page_count, name)
        if offsets is None:
            offsets = _authoritative_page_offsets(doc, text.body, page_count, name)
        chunks: list[str] = []
        end = 0
        for number in sorted(pages):
            chunks.append(text.body[end : offsets[number - 1]])
            with closing(_render_page(doc, number, dpi, name)) as image:
                body = _markdown(model.transcribe(image), f"{name}, page {number}")
            separator = "\n" if number < page_count else ""
            chunks.append(f"## Page {number}\n\n{body}{separator}")
            end = offsets[number]
        chunks.append(text.body[end:])

    return ConvertedText(body="".join(chunks), model=f"{text.model} + {model.model_id}")


def _page_offsets(body: str, count: int, name: str) -> list[int] | None:
    """Find the unique ordered marker sequence, or return None if ambiguous."""
    if not body.endswith("\n") or body.endswith("\n\n") or "\r" in body:
        raise ConversionError(f"Invalid PDF page sections for {name!r}")
    first = _PAGE_MARKER.match(body)
    if first is None or first[1] != "1":
        raise ConversionError(f"Missing first PDF page marker for {name!r}")

    candidates = list(_PAGE_MARKER.finditer(body, first.end())) if count > 1 else []
    earliest = [0]
    for marker in candidates:
        if marker[1] == str(len(earliest) + 1):
            earliest.append(marker.start())
            if len(earliest) == count:
                break
    if len(earliest) != count:
        raise ConversionError(f"Missing or out-of-order PDF page markers for {name!r}")

    number = count
    for marker in reversed(candidates):
        if number == 1:
            break
        if marker[1] == str(number):
            if marker.start() != earliest[number - 1]:
                return None
            number -= 1
    return [*earliest, len(body)]


def _authoritative_page_offsets(
    doc: pymupdf.Document, body: str, count: int, name: str
) -> list[int]:
    """Resolve in-band headings only if the supplied body matches PDF extraction."""
    offsets = [0]
    for number in range(1, count + 1):
        with _pdf_page_io(name, number, "extract text from"):
            raw = doc.load_page(number - 1).get_text("text", sort=True, flags=_TEXT_FLAGS)
        extracted = _normalise(raw)
        section = f"## Page {number}"
        if extracted:
            section += f"\n\n{extracted}"
        section += "\n\n" if number < count else "\n"
        if not body.startswith(section, offsets[-1]):
            raise ConversionError(f"Ambiguous PDF page markers for {name!r}")
        offsets.append(offsets[-1] + len(section))
    if offsets[-1] != len(body):
        raise ConversionError(f"Ambiguous PDF page markers for {name!r}")
    return offsets


@contextmanager
def _open_pdf(name: str) -> Iterator[tuple[pymupdf.Document, int]]:
    doc = None
    try:
        with _LOCK:
            pymupdf.TOOLS.mupdf_warnings(reset=True)
            try:
                doc = pymupdf.open(name, filetype="pdf")
                if not doc.is_pdf or doc.needs_pass:
                    raise ConversionError(f"Not a readable PDF: {name!r}")
                count = doc.page_count
                if not count:
                    raise ConversionError(f"PDF has no pages: {name!r}")
            except ConversionError:
                raise
            except Exception as exc:
                raise ConversionError(f"Cannot open PDF {name!r}: {exc}") from exc
            finally:
                pymupdf.TOOLS.mupdf_warnings(reset=True)
        yield doc, count
    finally:
        if doc is not None:
            with _LOCK:
                try:
                    doc.close()
                finally:
                    pymupdf.TOOLS.mupdf_warnings(reset=True)


@contextmanager
def _pdf_page_io(name: str, number: int, action: str) -> Iterator[None]:
    with _LOCK:
        pymupdf.TOOLS.mupdf_warnings(reset=True)
        where = f"PDF {name!r}, page {number}"
        try:
            yield
        except Exception as exc:
            raise ConversionError(f"Cannot {action} {where}: {exc}") from exc
        finally:
            problems = pymupdf.TOOLS.mupdf_warnings(reset=True)
        # PyMuPDF puts errors and warnings together in this buffer. A successful
        # call can still have skipped damaged content, regardless of is_repaired.
        if problems:
            raise ConversionError(f"Cannot {action} {where}: {problems[:MAX_WARNING_CHARS]}")


def _render_page(
    doc: pymupdf.Document, number: int, dpi: int, name: str
) -> Image.Image:
    with _pdf_page_io(name, number, "render"):
        pix = doc.load_page(number - 1).get_pixmap(
            dpi=dpi, colorspace=pymupdf.csRGB, alpha=False
        )
        try:
            size, samples = (pix.width, pix.height), pix.samples
        finally:
            del pix
    return Image.frombytes("RGB", size, samples)
