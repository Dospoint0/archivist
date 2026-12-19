"""Offline system wiring with real txtai; fake model outputs are not accuracy evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import wave
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from typer.testing import CliRunner

from archivist import cli
from archivist.engine import AskModels, Components, Engine
from archivist.index import IndexDocument, open_index
from archivist.scan import Manifest
from archivist.types import Answer, Citation, Claim, Location

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "tests" / "fixtures" / "evaluation" / "vault"
SCRATCH = REPO / "tests" / "tmp"
NOW = datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
ALICE = "alice/chapter-01.md"
FAIR = "fairnilee/chapter-01.md"
ALICE_HEADING = "CHAPTER I. Down the Rabbit-Hole"
FAIR_HEADING = "CHAPTER I. The Old House"
ALICE_QUOTE = "Alice started to her feet"
FAIR_QUOTE = "Randal was all alone in the house"
ASK_ALICE = "What did Alice do when the Rabbit hurried off?"
ASK_FAIR = "Who was all alone in the old house?"
MISSING = "What was the old house's street number?"
UNSUPPORTED = "Alice sat back down."


def check(actual, expected, stimulus):
    assert actual == expected, f"input={stimulus!r}; expected={expected!r}; actual={actual!r}"


def contains(text, fragment, stimulus):
    assert fragment in text, f"input={stimulus!r}; expected to contain {fragment!r}; actual={text!r}"


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def copy_chapters(root, paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REFERENCE / path, target)
    return {path: (REFERENCE / path).read_bytes() for path in paths}


def check_originals(root, originals):
    # Compare bytes, but report compact hashes if a chapter was damaged.
    for name, original in originals.items():
        path = root / name
        actual = path.read_bytes() if path.is_file() else None
        expected_sha = hashlib.sha256(original).hexdigest()
        actual_sha = None if actual is None else hashlib.sha256(actual).hexdigest()
        assert actual == original, f"input={name!r}; expected SHA-256={expected_sha}; actual SHA-256={actual_sha}"


@pytest.fixture
def space(monkeypatch):
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(var, "1")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="archivist-integration-", dir=SCRATCH) as tmp:
        area = Path(tmp)
        root = area / "vault"
        root.mkdir()
        yield root, area / "app-data"


class FakeModel:
    context_tokens = 65536

    def count_messages(self, system, user):
        return len(system) + len(user)


class Extract(FakeModel):
    def __init__(self, findings):
        self.findings = findings

    def complete_json(self, system, user, *, schema, max_tokens):
        return json.dumps({"entities": [
            {"name": name, "type": "person", "aliases": [],
             "mentions": [{"kind": "fact", "text": quote, "quote": quote}]}
            for name, quote in self.findings if quote in user
        ]})


class Summarize(FakeModel):
    def complete_json(self, system, user, *, schema, max_tokens):
        return '{"summary":"This material records events involving its characters."}'


class Embed:
    profile_id = "offline-integration-v1"
    input_limit = 20000
    prefix_headroom = 512

    def count_tokens(self, prepared):
        return len(prepared)

    def embed(self, text):
        # Nonzero, fixed-width vectors. Ranking is not a model-quality test.
        return [[1.0, 1.0 + ("alice" in s.casefold()), 1.0 + ("randal" in s.casefold()),
                 1.0 + ("rabbit" in s.casefold())] for s in text]


class Draft(FakeModel):
    def __init__(self, models):
        self.models = models

    def complete_json(self, system, user, *, schema, max_tokens):
        request = json.loads(user)
        self.models.drafts.append(request)
        question = request["question"]
        if question in self.models.abstain:
            return '{"claims":[]}'
        path, quote = self.models.answers[question]
        candidates = [p for p in request["passages"] if p["file"] == path and quote in p["text"]]
        if not candidates:
            return '{"claims":[]}'
        answer = quote
        if question == ASK_ALICE and not request["failed_claims"]:
            answer = UNSUPPORTED  # valid literal quote, unsupported claim text
        return json.dumps({"claims": [{"text": answer, "quote": quote,
                                      "passage": candidates[0]["index"]}]})


class Rank:
    def __init__(self, models):
        self.models = models

    def score(self, question, texts):
        self.models.searches.append(question)
        _, quote = self.models.answers[question]
        return [10.0 if quote in text else 0.0 for text in texts]


class Models:
    def __init__(self, *, answers, findings, abstain=(), speech=None):
        self.answers = answers
        self.abstain = abstain
        self.extract = Extract(findings)
        self.speech_model = speech
        self.embed = Embed()
        self.borrows = []
        self.closes = []
        self.active = None
        self.drafts = []
        self.searches = []
        self.updates = []
        self.index_opens = []
        self.ask_group = None
        self.group_loads = 0

    def model_id(self, role):
        return f"fake-{role}"

    @contextmanager
    def borrow(self, role, model):
        check(self.active, None, f"overlapping model contexts at {role}")
        self.active = role
        self.borrows.append(role)
        try:
            yield model
        finally:
            self.active = None

    def speech(self):
        check(self.speech_model is not None, True, "speech attempted without audio fixture")
        return self.borrow("speech", self.speech_model)

    def vision(self):
        pytest.fail("input=text-layer PDF / text / audio; expected zero vision loads; actual vision load")

    def extraction(self):
        return self.borrow("extraction", self.extract)

    def summarizer(self):
        return self.borrow("summarizer", Summarize())

    def embedding(self):
        return self.borrow("embedding", self.embed)

    def ask(self):
        if self.ask_group is None:
            self.ask_group = AskModels(self.embed, Rank(self), Draft(self))
            self.group_loads += 1
        return self.borrow("ask", self.ask_group)

    def close(self):
        check(self.active, None, "Engine.close with borrowed model")
        self.ask_group = None
        self.closes.append(True)

    def open_index(self, path, profile):
        # Observe only the documented IndexStore call boundary. All search and
        # persistence still run in the real implementation.
        self.index_opens.append(path)
        return ObservedIndex(open_index(path, profile), self.updates)


class ObservedIndex:
    def __init__(self, index, updates):
        self.index = index
        self.updates = updates

    def update(self, changed, deleted):
        check(all(isinstance(doc, IndexDocument) for doc in changed), True, changed)
        self.updates.append((tuple(doc.file for doc in changed), tuple(deleted)))
        self.index.update(changed, deleted)

    def hybrid(self, question, *, limit):
        return self.index.hybrid(question, limit=limit)

    def neighbors(self, files):
        return self.index.neighbors(files)

    def chunks_for(self, files):
        return self.index.chunks_for(files)

    def close(self):
        self.index.close()


def wire_cli(monkeypatch, data_dir, models):
    def components():
        return Components(models=models, scan_dpi=96, open_index=models.open_index)

    def engine():
        return Engine(components, data_dir=data_dir, now=lambda: NOW)

    monkeypatch.setattr(cli, "app_data_dir", lambda: data_dir)
    monkeypatch.setattr(cli, "make_engine", engine)
    runner = CliRunner()

    def run(*args, code=0, input=None):
        result = runner.invoke(cli.app, [str(a) for a in args], input=input)
        context = (args, result.output, repr(result.exception))
        check(result.exit_code, code, context)
        return result

    return run, engine


def check_fresh(engine, root):
    instance = engine()
    try:
        scan = instance.status(root).scan
        check((scan.stale, scan.new, scan.changed, scan.deleted, scan.orphaned, scan.edited, scan.missing, scan.errors),
              (False, (), (), (), (), (), (), ()), "public scan immediately after successful sync")
    finally:
        instance.close()


def manifest_by_path(root):
    entries = {entry.path: entry for entry in Manifest.load(root).entries()}
    check((root / ".archivist/manifest.json").is_file(), True, "published manifest")
    for name, entry in entries.items():
        generated = root / name
        check(generated.is_file(), True, name)
        check(entry.hash, "sha256:" + hashlib.sha256(generated.read_bytes()).hexdigest(), name)
        contains(generated.read_text(encoding="utf-8"), "archivist:", name)
    return entries


def verified(quote, path, **location):
    return Answer(status="verified", summary=quote, claims=(
        Claim(text=quote, quote=quote, source=Citation(file=path, location=Location(**location))),
    ))


def test_cli_publishes_and_reopens_two_book_index(space, monkeypatch):
    root, data_dir = space
    originals = copy_chapters(root, (ALICE, FAIR))
    models = Models(answers={ASK_ALICE: (ALICE, ALICE_QUOTE), ASK_FAIR: (FAIR, FAIR_QUOTE),
                             MISSING: (FAIR, FAIR_QUOTE)},
                    findings=[("Alice", ALICE_QUOTE), ("Randal", FAIR_QUOTE)], abstain={MISSING})
    run, engine = wire_cli(monkeypatch, data_dir, models)

    before = snapshot(root)
    run("status", root, code=3)
    check(snapshot(root), before, "status before first sync")
    check(models.borrows, [], "status must not borrow models")
    run("sync", root)
    check(models.borrows, ["extraction", "summarizer", "embedding"], "initial sync model batch order")
    check_originals(root, originals)
    manifest = manifest_by_path(root)
    for path, name in ((ALICE, "Alice"), (FAIR, "Randal")):
        companion = path + ".md"
        entry = manifest.get(companion)
        check(None if entry is None else (entry.kind, entry.sources), ("companion", (path,)), companion)
        contains((root / companion).read_text(encoding="utf-8"), "[[", companion)
        contains((root / companion).read_text(encoding="utf-8"), name, companion)
    kinds = {entry.kind for entry in manifest.values()}
    contains(kinds, "entity", "extraction feeds generated entity pages")
    contains(kinds, "folder_summary", "summarizer feeds generated folder pages")
    check(set(snapshot(root)) - set(originals) - {".archivist/manifest.json"}, set(manifest),
          "all new vault files are tracked")

    # Each CLI invocation closes its Engine. A new Engine retrieves from disk.
    published = snapshot(root)
    check_fresh(engine, root)
    run("status")
    result = run("ask", ASK_ALICE, "--json")
    check(Answer.model_validate_json(result.stdout), verified(ALICE_QUOTE, ALICE, heading=ALICE_HEADING), ASK_ALICE)
    check(models.searches, [ASK_ALICE], "retry must reuse the same search")
    check([r["failed_claims"] for r in models.drafts], [[], [{
        "text": UNSUPPORTED, "quote": ALICE_QUOTE,
        "source": {"file": ALICE, "location": Location(heading=ALICE_HEADING).model_dump()},
    }]], "one retry receives exactly the failed claim")

    result = run("ask", MISSING)
    contains(result.stdout, "Not found in your notes.", MISSING)
    contains(result.stdout, f"Closest note: {FAIR}", MISSING)
    check([r["question"] for r in models.drafts], [ASK_ALICE, ASK_ALICE, MISSING, MISSING],
          "one retry even when initial draft is empty")
    check(snapshot(root), published, "status / ask must not change the vault")
    check(models.active, None, "CLI returned after closing model borrow")

    prior_searches = len(models.searches)
    prior_closes = len(models.closes)
    prior_groups = models.group_loads
    prior_opens = len(models.index_opens)
    chat = run("chat", input=f"{ASK_ALICE}\n{ASK_FAIR}\n:quit\n")
    contains(chat.stdout, ALICE_QUOTE, ("chat", ASK_ALICE))
    contains(chat.stdout, FAIR_QUOTE, ("chat", ASK_FAIR))
    contains(chat.stdout, f"{ALICE} › {ALICE_HEADING}", ("chat citation", ASK_ALICE))
    contains(chat.stdout, f"{FAIR} › {FAIR_HEADING}", ("chat citation", ASK_FAIR))
    check(models.group_loads - prior_groups, 1, "chat follow-ups reuse one resident group")
    check(len(models.index_opens) - prior_opens, 1, "chat follow-ups reuse one opened index")
    check(models.searches[prior_searches:], [ASK_ALICE, ASK_FAIR], "one search per chat question")
    check(models.closes[prior_closes:], [True], "chat closes once on :quit")
    check(snapshot(root), published, "chat must not change the vault")

    def sync():
        instance = engine()
        try:
            report = instance.sync(root)
            check(report.errors, (), "sync issues")
            return report
        finally:
            instance.close()

    prior_updates = len(models.updates)
    prior_borrows = len(models.borrows)
    noop = sync()
    check((noop.created, noop.updated, noop.deleted, noop.repaired), ((), (), (), ()), "no-op sync")
    check(models.updates[prior_updates:], [], "no-op sync must not update the index")
    check(models.borrows[prior_borrows:], [], "no-op sync must not borrow models")
    check(snapshot(root), published, "no-op sync leaves generated bytes unchanged")

    new_heading = "Local edit to chapter I"
    new_quote = "Alice did not move at all"
    edit_question = "What does the edited note say Alice did?"
    models.answers[edit_question] = (ALICE, new_quote)
    models.extract.findings.append(("Alice", new_quote))
    edited = originals[ALICE].decode().replace(ALICE_HEADING, new_heading).replace(ALICE_QUOTE, new_quote).encode()
    (root / ALICE).write_bytes(edited)
    originals[ALICE] = edited
    before = snapshot(root)
    stale = run("status", root, code=3)
    contains(stale.stderr, "Index out of date: 0 new, 1 changed, 0 deleted.", ALICE)
    stale_answer = run("ask", root, ASK_ALICE, "--json")
    contains(stale_answer.stderr, "Index out of date: 0 new, 1 changed, 0 deleted.", ASK_ALICE)
    check(Answer.model_validate_json(stale_answer.stdout), verified(ALICE_QUOTE, ALICE, heading=ALICE_HEADING),
          "stale ask sees last published index")
    check(snapshot(root), before, "status and stale ask did not change the vault")

    changed = sync()
    check((changed.created, changed.updated, changed.deleted), ((), (ALICE,), ()), "one edited chapter")
    index_delta = models.updates[prior_updates:]
    check(len(index_delta), 1, index_delta)
    contains(index_delta[0][0], ALICE, "edited user note in the persisted index delta")
    check(FAIR in index_delta[0][0], False, index_delta)
    check(index_delta[0][1], (), index_delta)
    run("status", root)
    check(Answer.model_validate_json(run("ask", edit_question, "--json").stdout),
          verified(new_quote, ALICE, heading=new_heading), edit_question)
    superseded = Answer.model_validate_json(run("ask", ASK_ALICE, "--json").stdout)
    check((superseded.status, superseded.claims), ("not_found", ()), "superseded quote")
    check_originals(root, originals)

    prior_updates = len(models.updates)
    (root / FAIR).unlink()
    del originals[FAIR]
    run("status", root, code=3)
    deleted = sync()
    check((deleted.created, deleted.updated, deleted.deleted), ((), (), (FAIR,)), "one deleted chapter")
    index_delta = models.updates[prior_updates:]
    check(len(index_delta), 1, index_delta)
    contains(index_delta[0][1], FAIR, "deleted user note in the persisted index delta")
    check((root / (FAIR + ".md")).exists(), False, "orphan companion removed")
    check((FAIR + ".md") in manifest_by_path(root), False, "orphan manifest entry removed")
    run("status", root)
    removed = Answer.model_validate_json(run("ask", ASK_FAIR, "--json").stdout)
    check((removed.status, removed.claims, removed.closest_note), ("not_found", (), ALICE), ASK_FAIR)
    check_originals(root, originals)


def write_wav(path, sign):
    # 1.25 s stereo 8 kHz signed PCM, with unequal channels. No recording.
    frames = b"".join(struct.pack("<hh", sign * (8000 + i % 100), sign * 3500) for i in range(10000))
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(frames)


def write_pdf_excerpt(path, source, excerpt):
    import pymupdf

    chapter = (REFERENCE / source).read_text(encoding="utf-8")
    contains(chapter, excerpt, source)
    # Page 1 is intentionally nonempty, so vision should never be loaded.
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Public-domain chapter excerpt")
        document.new_page().insert_text((72, 72), excerpt)
        document.save(path, no_new_id=True)


class TinySpeech:
    model_id = "fake-speech"

    def __init__(self):
        self.received = []

    def transcribe(self, pcm):
        import numpy as np

        from archivist.convert.audio import Segment, Transcription

        self.received.append((pcm.shape, pcm.dtype.name, pcm.flags.c_contiguous))
        peak = float(np.max(np.abs(pcm)))
        check(0.01 < peak <= 1.0, True, f"normalised stereo WAV peak {peak}")
        quote = ALICE_QUOTE if pcm.mean() > 0 else FAIR_QUOTE
        return Transcription(language="en", segments=(
            Segment(start=1.20, text=quote), Segment(start=0.10, text="Opening words."),
        ))


def test_local_text_layer_pdfs_and_pyav_wavs(space, monkeypatch):
    """Synthetic mixed-media subset, not the reference vault or LibriVox accuracy run."""
    root, data_dir = space
    originals = copy_chapters(root, ("alice/chapter-03.md", "fairnilee/chapter-03.md"))
    alice_pdf = "alice/chapter-02.pdf"
    fair_pdf = "fairnilee/chapter-02.pdf"
    pdf_quotes = {alice_pdf: "now more than nine feet high", fair_pdf: "he looked neither to right nor to left."}
    wav_quotes = {"alice/chapter-01.wav": ALICE_QUOTE, "fairnilee/chapter-01.wav": FAIR_QUOTE}
    for path, quote in pdf_quotes.items():
        write_pdf_excerpt(root / path, path.removesuffix(".pdf") + ".md", quote)
        originals[path] = (root / path).read_bytes()
    for path, quote in wav_quotes.items():
        chapter = path.removesuffix(".wav") + ".md"
        contains((REFERENCE / chapter).read_text(encoding="utf-8"), quote, chapter)
        write_wav(root / path, 1 if path.startswith("alice/") else -1)
        originals[path] = (root / path).read_bytes()

    questions = {
        "How tall had Alice grown?": (alice_pdf, pdf_quotes[alice_pdf], Location(page=2)),
        "Where was Randal's father looking?": (fair_pdf, pdf_quotes[fair_pdf], Location(page=2)),
        "What does Alice's WAV companion say?": ("alice/chapter-01.wav", ALICE_QUOTE, Location(timestamp="00:00:01")),
        "What does Randal's WAV companion say?": ("fairnilee/chapter-01.wav", FAIR_QUOTE, Location(timestamp="00:00:01")),
    }
    speech = TinySpeech()
    models = Models(answers={q: (path + ".md", quote) for q, (path, quote, _) in questions.items()},
                    findings=[("Alice", ALICE_QUOTE), ("Randal", FAIR_QUOTE)], speech=speech)
    run, engine = wire_cli(monkeypatch, data_dir, models)
    instance = engine()
    try:
        report = instance.sync(root)
        check(report.errors, (), "tiny media sync issues")
        check(set(report.created), set(originals), "converted both text-layer PDFs and WAVs")
        check(models.borrows, ["speech", "extraction", "summarizer", "embedding"], "media batch order")
        check(speech.received, [((20000,), "float32", True)] * 2, "stereo 8 kHz WAV to mono 16 kHz")
    finally:
        instance.close()
    check_originals(root, originals)
    manifest = manifest_by_path(root)
    for path, quote, location in questions.values():
        companion = path + ".md"
        entry = manifest.get(companion)
        check(None if entry is None else (entry.kind, entry.sources), ("companion", (path,)), companion)
        marker = f"## Page {location.page}" if location.page is not None else f"[{location.timestamp}] {quote}"
        text = (root / companion).read_text(encoding="utf-8")
        contains(text, marker, companion)
        contains(text, quote, companion)

    published = snapshot(root)
    check_fresh(engine, root)
    run("status", root)
    for question, (path, quote, location) in questions.items():
        result = run("ask", question, "--json")
        check(Answer.model_validate_json(result.stdout),
              verified(quote, path + ".md", **location.model_dump(exclude_none=True)), question)
    check(snapshot(root), published, "asking about the synthetic mixed-media vault is read-only")
    check_originals(root, originals)


@pytest.mark.skipif(os.environ.get("ARCHIVIST_TEST_LIBRIVOX") != "1",
                    reason="set ARCHIVIST_TEST_LIBRIVOX=1 with the two checksummed local MP3s")
def test_opt_in_librivox_mp3_decode_only(space, monkeypatch):
    """Real recordings, no downloads or speech model; not word error rate evidence."""
    root, data_dir = space
    media = SCRATCH / "evaluation-media-mixed" / "vault"
    recordings = (
        ("alice", 12_744_133, "026ad4ed8739fec98453336dffc0111816f5613a"),
        ("fairnilee", 3_553_996, "ae36165ef88eb200823ea4011cae37b2bda7ab8e"),
    )
    originals = {}
    for book, size, sha1 in recordings:
        name = f"{book}-chapter-01.mp3"
        source = media / book / "chapter-01.mp3"
        check(source.is_file(), True, f"pre-acquired LibriVox file at {source}")
        data = source.read_bytes()
        check((len(data), hashlib.sha1(data).hexdigest()), (size, sha1), source)
        (root / name).write_bytes(data)
        originals[name] = data

    class RecordingSpeech:
        model_id = "fake-speech"

        def __init__(self):
            self.lengths = []

        def transcribe(self, pcm):
            from archivist.convert.audio import Segment, Transcription

            check((pcm.ndim, pcm.dtype.name, pcm.flags.c_contiguous), (1, "float32", True), "MP3 decoded PCM")
            self.lengths.append(len(pcm))
            # Deliberate placeholder; no actual transcription/alignment is claimed.
            return Transcription(language="en", segments=(Segment(start=0.0, text="Decoded local recording."),))

    speech = RecordingSpeech()
    models = Models(answers={}, findings=[], speech=speech)
    run, _ = wire_cli(monkeypatch, data_dir, models)
    run("sync", root)
    check(len(speech.lengths), 2, "LibriVox decode calls")
    for actual, seconds in zip(sorted(speech.lengths), (221.83, 796.50), strict=True):
        check(abs(actual / 16000 - seconds) < 1.0, True, f"PCM duration {actual / 16000}s versus archive {seconds}s")
    check_originals(root, originals)
    manifest = manifest_by_path(root)
    for name in originals:
        companion = name + ".md"
        entry = manifest.get(companion)
        check(None if entry is None else (entry.kind, entry.sources), ("companion", (name,)), companion)
