import json
from contextlib import contextmanager
from pathlib import Path

from archivist.convert.audio import Segment, Transcription
from archivist.convert.image import VisionResult
from archivist.engine import AskModels, Components
from archivist.index import IndexedChunk, IndexDocument, IndexHit
from archivist.types import Location


def eq(case, actual, expected):
    assert actual == expected, f"input={case!r}; expected={expected!r}; actual={actual!r}"


def includes(case, actual, expected):
    assert expected in actual, f"input={case!r}; expected to include {expected!r}; actual={actual!r}"


def tree(root):
    """Compare names, bytes and symlink destinations without following links."""
    result = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            result[name] = ("link", str(path.readlink()))
        elif path.is_file():
            result[name] = ("file", path.read_bytes())
        elif path.is_dir():
            result[name] = ("directory",)
    return result


class JsonModel:
    context_tokens = 8192

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def count_messages(self, system, user):
        return 128

    def complete_json(self, system, user, *, schema, max_tokens):
        self.calls.append(user)
        return self.reply(user)


class FakeModels:
    profile_id = "test-embedding-v1"
    input_limit = 512
    prefix_headroom = 32
    transcripts = ("The archive bell rang.", "A second bell rang.")

    def __init__(self):
        self.events = []
        self.active = None
        self.close_count = 0
        self.entities = {}  # grounded source sentence -> (entity name, aliases)
        self.extract_hook = None
        self.extractor = JsonModel(self.extract)
        self.summary = JsonModel(lambda user: '{"summary":"A summary of the archive."}')
        self.responses = []
        self.answer = JsonModel(self.complete_answer)
        self.support_check = None
        self.rank_calls = []
        self.speech_calls = 0
        self.fail_speech = False
        self.vision_calls = 0

    def complete_answer(self, user):
        if not self.responses:
            raise AssertionError(f"input={user!r}; expected no further drafts; actual an extra completion")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def extract(self, user):
        if self.extract_hook is not None:
            self.extract_hook(user)
        return json.dumps({"entities": [
            {"name": name, "type": "person", "aliases": aliases,
             "mentions": [{"kind": "fact", "text": sentence, "quote": sentence}]}
            for sentence, (name, aliases) in self.entities.items() if sentence in user
        ]})

    def model_id(self, role):
        return f"fake-{role}"

    def count_tokens(self, prepared):
        return len(prepared.split())

    def embed(self, text):
        return [[1.0, 0.0] for _ in text]

    def score(self, question, texts):
        self.rank_calls.append((question, tuple(texts)))
        return [1.0] * len(texts)

    @contextmanager
    def borrow(self, role, model):
        eq(f"enter {role} model batch", self.active, None)
        self.active = role
        self.events.append(("enter", role))
        try:
            yield model
        finally:
            self.events.append(("leave", role))
            self.active = None

    def speech(self):
        return self.borrow("speech", FakeSpeech(self))

    def vision(self):
        return self.borrow("vision", FakeVision(self))

    def extraction(self):
        return self.borrow("extraction", self.extractor)

    def summarizer(self):
        return self.borrow("summarizer", self.summary)

    def embedding(self):
        return self.borrow("embedding", self)

    def ask(self):
        return self.borrow("ask", AskModels(self, self, self.answer, self.support_check))

    def close(self):
        eq("close with no live model batch", self.active, None)
        self.close_count += 1


class FakeSpeech:
    model_id = "fake-speech"

    def __init__(self, models):
        self.models = models

    def transcribe(self, pcm):
        self.models.speech_calls += 1
        if self.models.fail_speech:
            raise ValueError("fake speech failed")
        sentence = self.models.transcripts[min(self.models.speech_calls - 1, 1)]
        return Transcription(language="en", segments=(Segment(start=0.0, text=sentence),))


class FakeVision:
    model_id = "fake-vision"

    def __init__(self, models):
        self.models = models

    def transcribe(self, image):
        self.models.vision_calls += 1
        return VisionResult(text="The archive lantern glowed.")


class IndexFactory:
    """Stores only documents published by update; search hits are test inputs."""

    def __init__(self):
        self.opens = []
        self.closed = []
        self.documents = {}
        self.updates = []
        self.searches = []
        self.hits = ()
        self.update_error = None

    def __call__(self, path, profile):
        self.opens.append(path)
        path.mkdir(parents=True, exist_ok=True)
        return FakeIndex(self, path)


class FakeIndex:
    def __init__(self, factory, path):
        self.factory = factory
        self.path = path

    def update(self, changed, deleted):
        changed, deleted = tuple(changed), tuple(deleted)
        owner = self.factory
        owner.updates.append((changed, deleted))
        if owner.update_error is not None:
            raise owner.update_error
        for file in deleted:
            owner.documents.pop(file, None)
        owner.documents.update((doc.file, doc) for doc in changed)
        (self.path / "fake-receipt").write_text("published", encoding="utf-8")

    def hybrid(self, question, *, limit):
        self.factory.searches.append(question)
        return self.factory.hits[:limit]

    def neighbors(self, files):
        return ()

    def chunks_for(self, files):
        return ()

    def close(self):
        self.factory.closed.append(self.path)


def hit(index, text, *, file="route.md", location=None):
    return IndexHit(
        chunk=IndexedChunk(id=str(index), file=file, location=location or Location(heading="Arrival"),
                           text=text, prepared=text),
        score=1.0,
        document=IndexDocument(file=file, kind="note", text=text),
    )


def completion(*claims):
    return json.dumps({"claims": [
        {"text": text, "quote": quote, "passage": index} for text, quote, index in claims
    ]})


class Rig:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.root = workspace / "notes"
        self.root.mkdir()
        self.data = workspace / "data"
        self.data.mkdir()
        self.models = FakeModels()
        self.index = IndexFactory()
        self.builds = 0

    def components(self):
        self.builds += 1
        return Components(models=self.models, open_index=self.index, scan_dpi=72)

    def note(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
