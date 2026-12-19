#!/usr/bin/env python3
"""Build a fresh evaluation vault under tests/tmp (PDFs offline; MP3s opt-in)."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests/fixtures/evaluation/vault"
SCRATCH = ROOT / "tests/tmp"
SNAPSHOT_SHA256 = "1cc5271e83a1ab07f843a6a9b1698a37fc70fd0de4799f114e9dadff82fc9c0a"


@dataclass(frozen=True)
class Recording:
    catalog_url: str
    item: str
    filename: str
    edition: str
    duration_seconds: float
    size_bytes: int
    sha1: str
    md5: str

    @property
    def url(self) -> str:
        return f"https://archive.org/download/{self.item}/{self.filename}"

    @property
    def metadata_url(self) -> str:
        return f"https://archive.org/metadata/{self.item}"


@dataclass(frozen=True)
class Book:
    folder: str
    chapters: int
    ebook: int
    pdf_source_sha256: str
    recording: Recording


BOOKS = (
    Book(
        "alice", 12, 11,
        "fdc718a408b719940ee2242672929ff5681b7e72f880c9ab403c2fca70b94ef0",
        Recording(
            "https://librivox.org/alices-adventures-in-wonderland-by-lewis-carroll-4/",
            "alices_adventures_1003",
            "alices_adventures_01_carroll.mp3",
            "Version 2, Kara Shallenberg, 2010-03-18, section 01: Down the Rabbit-Hole",
            796.50, 12_744_133,
            "026ad4ed8739fec98453336dffc0111816f5613a",
            "039e478da95d79231c04637337d2dcf3",
        ),
    ),
    Book(
        "fairnilee", 13, 21934,
        "7858ddfb3737d8918fd9b33c6d81b282f8eee8e021f883aa5ba97a85fc9f6c5b",
        Recording(
            "https://librivox.org/the-gold-of-fairnilee-by-andrew-lang/",
            "thegoldoffairnilee_1707_librivox",
            "thegoldoffairnilee_01_lang_128kb.mp3",
            "John (LibriVox reader 6836), 2017-07-23, section 01: I.—The Old House",
            221.83, 3_553_996,
            "ae36165ef88eb200823ea4011cae37b2bda7ab8e",
            "36961a759e4226a57500b102fc9a1a2c",
        ),
    ),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fresh_destination(path: Path) -> Path:
    path = path.absolute()
    if (
        not path.is_relative_to(SCRATCH)
        or path == SCRATCH
        or ".." in path.parts
        or path.parent.resolve() != path.parent
        or SCRATCH.resolve() != SCRATCH
    ):
        raise ValueError("output must be a fresh path under tests/tmp without symlinks")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    if path.parent != SCRATCH and not path.parent.is_dir():
        raise ValueError(f"output parent directory must already exist: {path.parent}")
    return path


def _read_snapshot() -> dict[str, bytes]:
    chapters = {
        f"{book.folder}/chapter-{index:02d}.md": (
            REFERENCE / book.folder / f"chapter-{index:02d}.md"
        ).read_bytes()
        for book in BOOKS
        for index in range(1, book.chapters + 1)
    }
    listing = "".join(f"{_sha256(data)}  {name}\n" for name, data in chapters.items())
    if _sha256(listing.encode("utf-8")) != SNAPSHOT_SHA256:
        raise ValueError("reference corpus does not match the pinned snapshot SHA-256")
    return chapters


def _chapter_pdf(text: str) -> bytes:
    # Use PyMuPDF's bundled Times-Roman font with a Unicode mapping, not a system font.
    font = pymupdf.Font("tiro")
    lines = text.splitlines()
    margin, font_size, leading, lines_per_page = 54, 11, 14, 50
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": lines[0], "creator": f"PyMuPDF {pymupdf.VersionBind}"})
        for offset in range(0, len(lines), lines_per_page):
            page = pdf.new_page(width=595, height=842)
            page.insert_font(fontname="ChapterFont", fontbuffer=font.buffer)
            for row, line in enumerate(lines[offset:offset + lines_per_page]):
                if not line:
                    continue
                if (
                    any(not font.has_glyph(ord(char)) for char in line)
                    or font.text_length(line, fontsize=font_size) > page.rect.width - 2 * margin
                ):
                    raise ValueError(f"chapter line cannot be typeset losslessly: {line!r}")
                page.insert_text(
                    (margin, margin + row * leading), line,
                    fontname="ChapterFont", fontsize=font_size,
                )
        return pdf.tobytes(garbage=4, deflate=True, no_new_id=True)


def _check_audio_url(url: str, filename: str) -> None:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or not (host == "archive.org" or host.endswith(".archive.org"))
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
        or parts.path.rsplit("/", 1)[-1] != filename
    ):
        raise ValueError(f"refusing non-public Archive audio URL: {url}")


class _ArchiveRedirect(HTTPRedirectHandler):
    def __init__(self, filename: str) -> None:
        self.filename = filename

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_audio_url(newurl, self.filename)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_recording(source: Recording) -> tuple[bytes, str]:
    _check_audio_url(source.url, source.filename)
    # Do not pick up proxy credentials or install any auth/cookie handlers.
    opener = build_opener(ProxyHandler({}), _ArchiveRedirect(source.filename))
    request = Request(source.url, headers={"Accept-Encoding": "identity"})
    with opener.open(request, timeout=60) as response:
        final_url = response.geturl()
        _check_audio_url(final_url, source.filename)
        if response.status != 200:
            raise ValueError(f"unexpected HTTP status for {source.filename}: {response.status}")
        data = response.read(source.size_bytes + 1)
    if len(data) != source.size_bytes:
        raise ValueError(f"size mismatch for {source.filename}: expected {source.size_bytes} bytes")
    if hashlib.sha1(data, usedforsecurity=False).hexdigest() != source.sha1:
        raise ValueError(f"published SHA-1 mismatch for {source.filename}")
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != source.md5:
        raise ValueError(f"published MD5 mismatch for {source.filename}")
    return data, final_url


def _write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as out:
        out.write(data)


def build_vault(output: Path, *, fetch_audio: bool = False) -> Path:
    """Create vault/ and provenance.json in a new repo-scratch directory."""
    output = _fresh_destination(output)
    chapters = _read_snapshot()
    artifacts = {}
    provenance = []
    for book in BOOKS:
        chapter_two = f"{book.folder}/chapter-02.md"
        markdown = chapters.pop(chapter_two)
        source_sha256 = _sha256(markdown)
        if source_sha256 != book.pdf_source_sha256:
            raise ValueError(f"source SHA-256 mismatch for {chapter_two}")
        text = markdown.decode("utf-8").removeprefix("# ")
        pdf = _chapter_pdf(text)
        pdf_path = f"{book.folder}/chapter-02.pdf"
        artifacts[pdf_path] = pdf
        provenance.append({
            "file": pdf_path, "size_bytes": len(pdf), "sha256": _sha256(pdf),
            "source_markdown": chapter_two, "source_markdown_sha256": source_sha256,
            "heading": text.splitlines()[0],
            "text_source_url": f"https://www.gutenberg.org/ebooks/{book.ebook}",
            "generator": "PyMuPDF", "generator_version": pymupdf.VersionBind,
        })
        if fetch_audio:
            chapter_one = f"{book.folder}/chapter-01.md"
            transcript = chapters.pop(chapter_one)
            recording = book.recording
            mp3, final_url = _fetch_recording(recording)
            mp3_path = f"{book.folder}/chapter-01.mp3"
            artifacts[mp3_path] = mp3
            provenance.append({
                **asdict(recording),
                "file": mp3_path, "sha256": _sha256(mp3),
                "url": recording.url, "final_url": final_url,
                "metadata_url": recording.metadata_url,
                "reference_markdown": chapter_one,
                "reference_markdown_sha256": _sha256(transcript),
            })

    # Publish nothing until all inputs and downloads have been verified.
    _fresh_destination(output)
    SCRATCH.mkdir(exist_ok=True)
    output.mkdir()
    vault = output / "vault"
    vault.mkdir()
    for book in BOOKS:
        (vault / book.folder).mkdir()
    for name, data in (chapters | artifacts).items():
        _write_new(vault / name, data)
    manifest = {
        "vault": "vault",
        "mode": "mixed" if fetch_audio else "pdf-only",
        "reference_vault": REFERENCE.relative_to(ROOT).as_posix(),
        "reference_snapshot_sha256": SNAPSHOT_SHA256,
        "media": provenance,
    }
    report = output / "provenance.json"
    _write_new(report, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"Vault: {vault}\nProvenance: {report}")
    for record in provenance:
        print(f"SHA-256 {record['sha256']}  {record['file']}")
    return vault


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-audio", action="store_true", help="fetch the two pinned LibriVox MP3s")
    parser.add_argument("--output", type=Path, help="fresh directory under tests/tmp")
    args = parser.parse_args()
    default_name = "evaluation-media-mixed" if args.fetch_audio else "evaluation-media-pdf"
    try:
        build_vault(args.output or SCRATCH / default_name, fetch_audio=args.fetch_audio)
    except (OSError, ValueError, HTTPException) as exc:
        print(f"Evaluation media preparation stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
