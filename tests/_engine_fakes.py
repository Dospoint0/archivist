"""Deterministic fakes for the engine's `Components` (no models, no txtai)."""

from __future__ import annotations

import contextlib
import json
import re
import wave
from pathlib import Path

from archivist.convert.audio import Segment, Transcription
from archivist.convert.image import VisionResult
from archivist.engine import AskModels, Components
from archivist.index import IndexHit, chunk_document

WORD = re.compile(r"\w+")


def words(text):
    return {w.casefold() for w in WORD.findall(text) if len(w) > 3}


def sentences(text):
    return [s.strip() for s in re.findall(r"[^.!?\n]+[.!?]", text) if s.strip()]


class FakeLLM:
    context_tokens = 100_000

    def __init__(self):
        self.calls = []

    def count_messages(self, system, user):
        return (len(system) + len(user)) // 4 + 10


class FakeExtraction(FakeLLM):
    """Finds the known entity names; one fact per sentence naming them."""

    def __init__(self, names=("Grimble", "Smaug", "Fairnilee")):
        super().__init__()
        self.names = names
        self.requests = []  # full request payloads, including D58 exclusions

    def complete_json(self, system, user, *, schema, max_tokens):
        request = json.loads(user)
        self.requests.append(request)
        text = request["text"]
        self.calls.append(text)
        entities = []
        for name in self.names:
            found = [s for s in sentences(text) if name in s]
            if found:
                entities.append({
                    "name": name, "type": "person", "aliases": [],
                    "mentions": [{"kind": "fact", "text": s, "quote": s} for s in found],
                })
        return json.dumps({"entities": entities})


class FakeSummary(FakeLLM):
    def complete_json(self, system, user, *, schema, max_tokens):
        self.calls.append(user)
        return json.dumps({"summary": "A short summary of these notes."})


class FakeAnswer(FakeLLM):
    """Default: extractive claim from the first passage sharing a word with the question.

    `script` (optional) is a list of functions payload -> list of claim dicts,
    one per attempt, for retry tests.
    """

    def __init__(self, script=None):
        super().__init__()
        self.script = list(script) if script else None

    def complete_json(self, system, user, *, schema, max_tokens):
        payload = json.loads(user)
        self.calls.append(payload)
        if self.script is not None:
            return json.dumps({"claims": self.script.pop(0)(payload)})
        question = words(payload["question"])
        for row in payload["passages"]:
            for sentence in sentences(row["text"]):
                if words(sentence) & question:
                    return json.dumps(
                        {"claims": [{"text": sentence, "quote": sentence, "passage": row["index"]}]}
                    )
        return json.dumps({"claims": []})


class FakeEmbedding:
    profile_id = "fake-embed-1"
    input_limit = 256
    prefix_headroom = 64

    def count_tokens(self, prepared):
        return len(prepared.split()) + 2

    def embed(self, texts):
        return [[float(len(t))] for t in texts]


class FakeRanker:
    def __init__(self):
        self.calls = 0

    def score(self, question, texts):
        self.calls += 1
        q = words(question)
        return [float(len(words(t) & q)) for t in texts]


class FakeSpeech:
    model_id = "fake-whisper"

    def transcribe(self, pcm):
        return Transcription(
            language="en",
            segments=(Segment(start=1.0, text="The dragon Smaug sleeps under the mountain."),),
        )


class FakeVision:
    model_id = "fake-vlm"

    def __init__(self, fail_on=(), text="Grimble the innkeeper keeps a blue lantern."):
        self.fail_on = fail_on
        self.text = text
        self.calls = 0

    def transcribe(self, image):
        self.calls += 1
        if self.calls in self.fail_on:
            return VisionResult(text="", description="")  # converter raises ConversionError
        return VisionResult(text=self.text)


# --- index ------------------------------------------------------------------------------

STORES = {}  # data_dir -> {file: (doc, chunks)}: survives reopen like the real index


class FakeIndex:
    def __init__(self, data_dir, profile, fail_update=False):
        self.data_dir = Path(data_dir)
        self.profile = profile
        self.docs = STORES.setdefault(str(self.data_dir), {})
        self.fail_update = fail_update
        self.closed = False

    def update(self, changed, deleted):
        if self.fail_update:
            from archivist.errors import ArchivistError

            raise ArchivistError("index write failed")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for file in deleted:
            self.docs.pop(file, None)
        for doc in changed:
            self.docs[doc.file] = (doc, chunk_document(doc, self.profile))

    def hybrid(self, question, *, limit):
        q = words(question)
        hits = []
        for doc, chunks in self.docs.values():
            for chunk in chunks:
                score = len(words(chunk.text) & q)
                if score:
                    hits.append(IndexHit(chunk=chunk, score=float(score), document=doc))
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return tuple(hits[:limit])

    def neighbors(self, files):
        found = set()
        for doc, _ in self.docs.values():
            for target in doc.targets:
                if doc.file in files and target in self.docs:
                    found.add(target)
                if target in files:
                    found.add(doc.file)
        return tuple(sorted(found))

    def chunks_for(self, files):
        return tuple(
            IndexHit(chunk=c, score=0.0, document=self.docs[f][0])
            for f in sorted(set(files)) if f in self.docs for c in self.docs[f][1]
        )

    def close(self):
        self.closed = True


# --- model set ------------------------------------------------------------------------------


class FakeModels:
    def __init__(self, *, answer=None, support_check=None, vision=None, extraction=None,
                 summary=None, broken=()):
        self.borrows = []
        self.closed = False
        self.speech_model = FakeSpeech()
        self.vision_model = vision or FakeVision()
        self.extraction_model = extraction or FakeExtraction()
        self.summary_model = summary or FakeSummary()
        self.embedding_model = FakeEmbedding()
        self.ranker = FakeRanker()
        self.answer = answer or FakeAnswer()
        self.support_check = support_check
        self.broken = set(broken)  # roles whose load fails like a runtime error

    def model_id(self, role):
        return f"fake-{role}"

    @contextlib.contextmanager
    def _borrow(self, role, value):
        if role in self.broken:
            raise RuntimeError(f"{role} model failed to load")
        self.borrows.append(role)
        yield value

    def speech(self):
        return self._borrow("audio", self.speech_model)

    def vision(self):
        return self._borrow("image", self.vision_model)

    def extraction(self):
        return self._borrow("extraction", self.extraction_model)

    def summarizer(self):
        return self._borrow("summarizer", self.summary_model)

    def embedding(self):
        return self._borrow("embedding", self.embedding_model)

    def ask(self):
        return self._borrow(
            "ask",
            AskModels(
                embedding=self.embedding_model, ranker=self.ranker, answer=self.answer,
                support_check=self.support_check,
            ),
        )

    def close(self):
        self.closed = True


def components(models=None, *, fail_update=False, opened=None):
    models = models or FakeModels()

    def open_index(data_dir, profile):
        index = FakeIndex(data_dir, profile, fail_update=fail_update)
        if opened is not None:
            opened.append(index)
        return index

    return Components(models=models, scan_dpi=72, open_index=open_index)


# --- vault fixtures ------------------------------------------------------------------------


def write_wav(path, seconds=0.5, rate=16_000):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x01\x00" * int(seconds * rate))


def write_png(path):
    from PIL import Image

    Image.new("RGB", (32, 32), "white").save(path)


def write_pdf(path, pages):
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def make_vault(root):
    root.mkdir()
    (root / "campaign").mkdir()
    (root / "campaign" / "session1.md").write_text(
        "# Tavern\n\nGrimble gave the party the lantern quest.\n", encoding="utf-8"
    )
    (root / "campaign" / "notes.txt").write_text(
        "Nothing much happened today in the forest camp.\n", encoding="utf-8"
    )
    write_png(root / "campaign" / "map.png")
    write_wav(root / "campaign" / "recording.wav")
    write_pdf(root / "lore.pdf", ["Fairnilee lived in the old border country of Scotland.", ""])
    return root


def tree(root):
    """{relative path: bytes} of every file under root (to prove user files unchanged)."""
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(Path(root).rglob("*")) if p.is_file()
    }
