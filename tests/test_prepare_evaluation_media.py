"""Offline tests for building the D85 media fixture; never download recordings."""

import hashlib
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
import pytest

from scripts import prepare_evaluation_media as media


@pytest.fixture
def scratch():
    media.SCRATCH.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="prepare-evaluation-media-test-", dir=media.SCRATCH) as path:
        yield Path(path)


def _files(vault):
    return {
        file.relative_to(vault).as_posix(): file.read_bytes()
        for file in vault.glob("*/*")
    }


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _test_recording(payload):
    return replace(
        media.BOOKS[0].recording,
        size_bytes=len(payload),
        sha1=hashlib.sha1(payload, usedforsecurity=False).hexdigest(),
        md5=hashlib.md5(payload, usedforsecurity=False).hexdigest(),
    )


def _mock_audio_response(monkeypatch, payload, final_url, *, limit):
    class Response(io.BytesIO):
        status = 200

        def geturl(self):
            return final_url

        def read(self, n=-1):
            assert n == limit, f"expected read capped at {limit}, got {n}"
            return super().read(n)

    class Opener:
        def open(self, request, *, timeout):
            assert request.full_url == media.BOOKS[0].recording.url
            assert request.get_method() == "GET"
            assert request.get_header("Authorization") is None
            assert request.get_header("Accept-encoding") == "identity"
            assert timeout > 0
            return Response(payload)

    monkeypatch.setattr(media, "build_opener", lambda *handlers: Opener())


def test_offline_vault_preserves_complete_pdf_text_and_reference(scratch, monkeypatch):
    def unexpected_network(*args, **kwargs):
        pytest.fail("offline build attempted network access")

    monkeypatch.setattr(media, "build_opener", unexpected_network)
    source = _files(media.REFERENCE)
    output = scratch / "offline"
    vault = media.build_vault(output)
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    records = {record["file"]: record for record in report["media"]}
    assert report["mode"] == "pdf-only"
    assert report["reference_snapshot_sha256"] == media.SNAPSHOT_SHA256
    assert set(records) == {"alice/chapter-02.pdf", "fairnilee/chapter-02.pdf"}

    preserved = source.copy()
    actual = _files(vault)
    for pdf, record in records.items():
        markdown = preserved.pop(pdf.removesuffix(".pdf") + ".md")
        expected_lines = [
            line for line in markdown.decode("utf-8").removeprefix("# ").splitlines()
            if line.strip()
        ]
        payload = actual.pop(pdf)
        with pymupdf.open(stream=payload, filetype="pdf") as doc:
            lines = [line for page in doc for line in page.get_text().splitlines() if line.strip()]
        assert lines == expected_lines, pdf  # includes Unicode punctuation/accents and indentation
        assert record["heading"] == expected_lines[0], pdf
        assert record["source_markdown_sha256"] == _sha256(markdown), pdf
        assert record["sha256"] == _sha256(payload), pdf
        assert record["size_bytes"] == len(payload), pdf
        assert record["generator_version"] == pymupdf.VersionBind, pdf
    assert actual == preserved
    assert _files(media.REFERENCE) == source


def test_cli_opt_in_replaces_both_chapters_in_each_book(scratch, monkeypatch):
    fetched = []

    def fake_fetch(recording):
        fetched.append(recording.url)
        return recording.filename.encode(), recording.url

    monkeypatch.setattr(media, "_fetch_recording", fake_fetch)
    output = scratch / "mixed"
    monkeypatch.setattr(sys, "argv", ["prepare", "--output", str(output), "--fetch-audio"])
    assert media.main() == 0
    actual = _files(output / "vault")
    assert actual.keys() == {
        path.replace("chapter-01.md", "chapter-01.mp3").replace("chapter-02.md", "chapter-02.pdf")
        for path in _files(media.REFERENCE)
    }
    assert fetched == [book.recording.url for book in media.BOOKS]
    report = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert report["mode"] == "mixed"
    for item in (record for record in report["media"] if record["file"].endswith(".mp3")):
        assert item["sha256"] == _sha256(actual[item["file"]])
        assert item["metadata_url"].startswith("https://archive.org/metadata/")
        assert len(item["sha1"]) == 40 and len(item["md5"]) == 32


def test_failed_second_download_leaves_no_partial_vault(scratch, monkeypatch):
    def fake_fetch(recording):
        if recording is media.BOOKS[1].recording:
            raise ValueError("published MD5 mismatch")
        return b"mock Alice recording", recording.url

    monkeypatch.setattr(media, "_fetch_recording", fake_fetch)
    output = scratch / "failed"
    with pytest.raises(ValueError, match="published MD5 mismatch"):
        media.build_vault(output, fetch_audio=True)
    assert not output.exists()


def test_refuses_existing_and_nonscratch_output_before_fetch(scratch, monkeypatch):
    def unexpected_snapshot():
        pytest.fail("output was not checked before beginning the build")

    monkeypatch.setattr(media, "_read_snapshot", unexpected_snapshot)
    output = scratch / "existing"
    output.mkdir()
    sentinel = output / "provenance.json"
    sentinel.write_bytes(b"keep me")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        media.build_vault(output, fetch_audio=True)
    assert sentinel.read_bytes() == b"keep me"
    with pytest.raises(ValueError, match="under tests/tmp"):
        media.build_vault(media.REFERENCE / "intruder", fetch_audio=True)
    link = scratch / "redirected"
    link.symlink_to(media.REFERENCE, target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        media.build_vault(link / "intruder", fetch_audio=True)


@pytest.mark.parametrize(
    ("changes", "error"),
    [({"size_bytes": 1}, "size mismatch"), ({"sha1": "0" * 40}, "SHA-1 mismatch"),
     ({"md5": "0" * 32}, "MD5 mismatch")],
)
def test_recording_checks_published_length_and_digests(monkeypatch, changes, error):
    payload = b"mock audio bytes"
    recording = _test_recording(payload)
    _mock_audio_response(monkeypatch, payload, recording.url, limit=recording.size_bytes + 1)
    assert media._fetch_recording(recording) == (payload, recording.url)
    changed = replace(recording, **changes)
    _mock_audio_response(monkeypatch, payload, recording.url, limit=changed.size_bytes + 1)
    with pytest.raises(ValueError, match=error):
        media._fetch_recording(changed)


@pytest.mark.parametrize(
    "url",
    ["http://archive.org/", "https://user:pass@archive.org/", "https://archive.org.example/",
     "https://archive.org:8000/", "https://example.com/"],
)
def test_unsafe_audio_redirect_is_rejected_before_following(url):
    recording = media.BOOKS[0].recording
    redirected = url + recording.filename
    handler = media._ArchiveRedirect(recording.filename)
    with pytest.raises(ValueError, match="refusing non-public Archive audio URL"):
        handler.redirect_request(None, None, 302, "", {}, redirected)
