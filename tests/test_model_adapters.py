"""Exercise the pinned chat dispatcher and adapters without GPU or model weights."""

import gc
import io
import json
import weakref
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from archivist import model_adapters as adapters
from archivist.catalog import (
    AnswerGroup, Artifact, Catalog, InputLimit, ModelDescriptor, Profile, RoleChoice,
    RoleLimit, Selection, load_catalog,
)
from archivist.convert.audio import Transcription
from archivist.errors import ConversionError
from archivist.runtime import LlamaCppHandle, ModelRuntimeError, RuntimeManager, VerifiedArtifact
from archivist.types import Citation, Claim, Location


@pytest.fixture(scope="module")
def pinned():
    from archivist._cuda import preload_cuda12

    preload_cuda12()
    import llama_cpp
    from llama_cpp import llama_chat_format

    assert llama_cpp.__version__ == "0.3.19"
    return llama_cpp, llama_chat_format


def fake_llama(pinned, *, context=128):
    lib, formats = pinned

    class Backend:
        # Use the actual 0.3.19 dispatch and Jinja renderer, but no inference.
        create_chat_completion = lib.Llama.create_chat_completion

        def __init__(self):
            self.chat_handler = None
            self.chat_format = "chat_template.custom"
            self._chat_handlers = {self.chat_format: formats.Jinja2ChatFormatter(
                "{{ bos_token }}{% for x in messages %}{{ x.role }}={{ x.content }};{% endfor %}"
                "{% if add_generation_prompt %}assistant={{ eos_token }}{% endif %}",
                eos_token="<end>", bos_token="<start>", stop_token_ids=[4243],
            ).to_chat_handler()}
            self.n_batch = context
            self.context_params = SimpleNamespace(embeddings=True, n_ubatch=context)
            self.verbose = False
            self.reply = "not parseable JSON"
            self.tokens = []
            self.completed = []
            self.embedded = []
            self.vectors = None
            self.n_tokens = 0

        def n_ctx(self):
            return context

        def n_embd(self):
            return 2

        def pooling_type(self):
            return lib.LLAMA_POOLING_TYPE_MEAN

        def tokenize(self, data, add_bos=True, special=False):
            self.tokens.append((data, add_bos, special))
            if special:
                data = data.replace(b"<start>", b"\x02").replace(b"<end>", b"\x03")
            return ([1] if add_bos else []) + list(data)

        def create_completion(self, **kwargs):
            self.completed.append(kwargs)
            if isinstance(self.reply, Exception):
                raise self.reply
            return {"id": "c", "created": 0, "model": "fake", "usage": {}, "choices": [
                {"text": self.reply, "logprobs": None, "finish_reason": "stop"},
            ]}

        def embed(self, inputs, *, normalize, truncate):
            self.embedded.append((inputs, normalize, truncate))
            for text in inputs:
                self.tokenize(text.encode())  # What the actual 0.3.19 API does inside embed.
            return self.vectors if self.vectors is not None else [[3.0, 4.0] for _ in inputs]

        def close(self):
            pass

    return Backend()


def profile(role, *, limit=60, output=12):
    return Profile(
        id=f"exact-{role}", model_id=f"model-{role}", runtime_id="fake",
        artifact_paths=(f"{role}.fixture",), min_system_ram_bytes=0, min_cuda_compute=None,
        roles=(RoleLimit(role=role, limit=InputLimit(
            unit="milliseconds" if role == "audio" else "tokens", max_input=limit,
            prefix_headroom_tokens=8 if role == "embedding" else 0,
            max_output_tokens=output if role in ("image", "answer", "extraction", "summarizer") else None,
        )),),
    )


def wrapped(model, settings):
    return LlamaCppHandle(settings.id, tuple(item.role for item in settings.roles), model)


@pytest.mark.parametrize("role", ["answer", "extraction", "summarizer"])
def test_text_count_is_exact_chat_dispatch_prompt_and_generation_is_constrained(pinned, role):
    settings = profile(role)
    llama = fake_llama(pinned)
    model = adapters.LlamaTextModel(wrapped(llama, settings), settings, role)
    expected = b"<start>system=policy;user=h\xc3\xa9;assistant=<end>"
    assert model.count_messages("policy", "hé") == len(b"\x02system=policy;user=h\xc3\xa9;assistant=\x03")
    assert llama.tokens == [(expected, False, True)]
    assert llama.completed == []

    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    # Invalid generated JSON is passed through to the text consumer's retry path.
    assert model.complete_json("policy", "hé", schema=schema, max_tokens=50) == llama.reply
    assert llama.tokens == [(expected, False, True), (expected, False, True)]
    generated, = llama.completed
    assert generated["prompt"] == list(b"\x02system=policy;user=h\xc3\xa9;assistant=\x03")
    assert (generated["temperature"], generated["stream"], generated["seed"], generated["max_tokens"]) == (0.0, False, 0, 12)
    assert 'name-kv' in generated["grammar"]._grammar


@pytest.mark.parametrize(("context", "limit"), [(128, 34), (46, 60)])
def test_text_refuses_input_over_catalog_or_real_context_without_sampling(pinned, context, limit):
    settings = profile("answer", limit=limit)
    llama = fake_llama(pinned, context=context)
    model = adapters.LlamaTextModel(wrapped(llama, settings), settings, "answer")
    with pytest.raises(ModelRuntimeError, match="prompt has 35 tokens"):
        model.complete_json("policy", "hé", schema={"type": "object"}, max_tokens=12)
    assert llama.completed == []


def test_missing_template_and_backend_failure_are_not_empty_completions(pinned):
    settings = profile("answer", limit=100)
    llama = fake_llama(pinned)
    handle = wrapped(llama, settings)
    llama.chat_format = "llama-2"  # The pinned library's implicit fallback.
    with pytest.raises(ModelRuntimeError, match="no supported chat template"):
        adapters.LlamaTextModel(handle, settings, "answer")
    llama.chat_format = "chatml"
    model = adapters.LlamaTextModel(handle, settings, "answer")
    llama.reply = OSError("native error")
    with pytest.raises(ModelRuntimeError, match="native error") as failure:
        model.complete_json("s", "u", schema={"type": "object"}, max_tokens=4)
    assert failure.value.__cause__ is llama.reply


def test_embeddings_use_explicit_role_prefixes_and_matching_tokenization(pinned):
    settings = profile("embedding", limit=16)
    llama = fake_llama(pinned)
    model = adapters.LlamaEmbedding(
        wrapped(llama, settings), settings, document_prefix="doc:", query_prefix="q:",
    )
    llama.tokens.clear()
    assert (model.profile_id, model.input_limit, model.prefix_headroom) == (settings.id, 16, 8)
    assert model.count_tokens("note") == 9
    assert model.count_query_tokens("note") == 7
    assert model.embed(["note"]) == ((0.6, 0.8),)
    assert model.embed_query("note") == (0.6, 0.8)
    assert llama.embedded == [(["doc:note"], False, False), (["q:note"], False, False)]
    assert llama.tokens == [(text, True, False) for text in (
        b"doc:note", b"q:note", b"doc:note", b"doc:note", b"q:note", b"q:note",
    )]
    with pytest.raises(ModelRuntimeError, match="17 tokens"):
        model.embed(["x" * 12])
    assert len(llama.embedded) == 2


def test_embeddings_keep_native_decodes_single_sequence_and_preserve_order(pinned, monkeypatch):
    from llama_cpp import llama_cpp as bindings

    lib, _ = pinned
    assert bindings.llama_context_default_params().n_seq_max == 1
    settings = profile("embedding", limit=16)
    llama = fake_llama(pinned)
    pending = []
    decoded = []

    def decode(batch):
        # These short inputs fit in one token batch, but must not share a
        # native decode: their sequence IDs would exceed the context capacity.
        assert [seq for _, seq in pending] == [0]
        decoded.append(pending[0][0][-1])

    llama._batch = SimpleNamespace(
        reset=pending.clear,
        add_sequence=lambda tokens, seq, _logits_all: pending.append((tokens, seq)),
    )
    llama._ctx = SimpleNamespace(ctx=object(), kv_cache_clear=lambda: None, decode=decode)
    llama.reset = lambda: None
    llama.embed = lib.Llama.embed.__get__(llama)
    monkeypatch.setattr(bindings, "llama_get_embeddings_seq", lambda ctx, seq: [decoded[-1], 0.0]
                        if decoded[-1] == ord("a") else [0.0, decoded[-1]])

    model = adapters.LlamaEmbedding(wrapped(llama, settings), settings)
    assert model.embed(["a", "b", "a"]) == ((1.0, 0.0), (0.0, 1.0), (1.0, 0.0))
    assert decoded == list(b"aba")
    with pytest.raises(ModelRuntimeError, match="17 tokens"):
        model.embed(["a", "x" * 16])
    assert decoded == list(b"aba"), "validate the whole request before decoding its first input"


@pytest.mark.parametrize("invalid", [[], [[]], [[1, 2], [3, 4]], [[1, 2, 3]],
                                     [[float("nan"), 1]], [[0, 0]], [[True, 1]], [["1", 2]]])
def test_embeddings_reject_invalid_vectors(pinned, invalid):
    settings = profile("embedding")
    llama = fake_llama(pinned)
    llama.vectors = invalid
    model = adapters.LlamaEmbedding(wrapped(llama, settings), settings)
    with pytest.raises(ModelRuntimeError):
        model.embed(["one"])


def test_vision_passes_png_in_memory_and_preserves_text(pinned):
    _, formats = pinned
    settings = profile("image")
    llama = fake_llama(pinned)
    observed = []

    class Handler(formats.Llava15ChatHandler):
        def __init__(self):
            self.mtmd_ctx = object()  # Setup has already loaded a projector.

        def __call__(self, *, llama, messages, **kwargs):
            image_url = messages[-1]["content"][0]["image_url"]["url"]
            assert image_url.startswith("data:image/png;base64,")
            with Image.open(io.BytesIO(self.load_image(image_url))) as im:
                observed.append(im.getpixel((0, 0)))
            # Stand in for actual MTMD tokenization/evaluation, including position.
            llama.n_tokens = 57
            completion = llama.create_completion(prompt=[7] * llama.n_tokens, **kwargs)
            return {"choices": [{"message": {"content": completion["choices"][0]["text"]}}]}

    llama.chat_handler = Handler()
    model = adapters.LlamaVision(wrapped(llama, settings), settings)
    with Image.new("RGB", (1, 1), (1, 41, 255)) as image:
        tight = profile("image", limit=56)
        with pytest.raises(ModelRuntimeError, match="prompt has 57 tokens"):
            adapters.LlamaVision(wrapped(llama, tight), tight).transcribe(image)
        assert llama.completed == []
        observed.clear()
        original = "  über\n第二行\n"
        llama.reply = json.dumps({"text": original, "description": ""})
        assert model.transcribe(image).text == original
        assert observed == [(1, 41, 255)]
        assert len(llama.completed[0]["prompt"]) == 57
        assert llama.completed[0]["max_tokens"] == 12
        llama.reply = '{"text":"", "description":"Blue dot."}'
        assert model.transcribe(image).description == "Blue dot."
        for malformed in ('', '{"text":"", "description":" "}',
                          '{"text":"label", "description":"guess"}',
                          '{"text":"", "text":"repeat", "description":""}'):
            llama.reply = malformed
            with pytest.raises(ConversionError, match="invalid vision completion"):
                model.transcribe(image)


def resident_models(pinned, monkeypatch, *, support=False, qualified=False):
    roles = ("audio", "image", "extraction", "summarizer", "embedding", "reranker", "answer")
    profiles = {role: profile(role) for role in roles}
    files = {role: Artifact(
        path=p.artifact_paths[0], url=f"https://huggingface.co/org/test/resolve/{'a'*40}/{role}",
        size_bytes=1, sha256="sha256:" + "0" * 64,
    ) for role, p in profiles.items()}
    catalog = Catalog(
        models=tuple(ModelDescriptor(
            id=p.model_id, label=p.id, roles=(role,),
            backend="faster_whisper" if role == "audio" else "llama_cpp",
            license_id="MIT", license_url="https://example.org/license", artifacts=(files[role],),
        ) for role, p in profiles.items()),
        profiles=tuple(profiles.values()), benchmarks=(), policy=load_catalog().policy,
    )
    selection = Selection(
        gpu_uuid="fake-gpu", ingest=tuple(RoleChoice(role=role, profile_id=profiles[role].id)
                                          for role in roles[:-2]),
        ask=AnswerGroup(
            embedding_profile_id=profiles["embedding"].id,
            reranker_profile_id=profiles["reranker"].id,
            answer_profile_id=profiles["answer"].id, support_check=support,
        ),
    )

    class Backend:
        def __init__(self):
            self.loaded = []
            self.closed = []

        def load(self, settings, artifacts, gpu_uuid):
            role = settings.roles[0].role
            llama = fake_llama(pinned)
            llama.close = lambda: self.closed.append(role)
            handle = wrapped(llama, settings)
            if role == "audio":
                handle.speech_model = SimpleNamespace(
                    transcribe=lambda pcm: Transcription(language="ja", segments=()),
                )
            if role == "answer" and qualified:
                handle.support_check = lambda claim, chunk: claim.quote == chunk
            self.loaded.append((role, weakref.ref(llama)))
            return handle

    class FakeRanker:
        def __init__(self, model, *, input_limit):
            assert input_limit == profiles["reranker"].roles[0].limit.max_input
            self._model = model

        def score(self, question, texts):
            return tuple(1.0 for _ in texts)

    monkeypatch.setattr(adapters, "LlamaRanker", FakeRanker)
    backend = Backend()
    manager = RuntimeManager(catalog, selection, backend, tuple(VerifiedArtifact(
        artifact=file, local_path=Path.cwd() / "tests" / file.path,
    ) for file in files.values()))
    return adapters.RuntimeModelSet(catalog, selection, manager), backend


def test_models_use_resident_handle_identity_and_clear_loans(pinned, monkeypatch):
    models, backend = resident_models(pinned, monkeypatch)
    with ExitStack() as stack:
        stack.callback(models.close)
        assert models.model_id("vision") == models.model_id("image") == "exact-image"
        assert models.model_id("speech") == models.model_id("audio") == "exact-audio"
        assert not backend.loaded
        with models.ask() as first:
            assert [role for role, _ in backend.loaded] == ["embedding", "reranker", "answer"]
            assert first.embedding.embed_query("query") == (0.6, 0.8)
            assert first.ranker.score("query", ["text"]) == (1.0,)
        with pytest.raises(ModelRuntimeError, match="active borrow"):
            first.embedding.embed_query("query")
        with pytest.raises(ModelRuntimeError, match="active borrow"):
            first.ranker.score("query", ["text"])
        with pytest.raises(ModelRuntimeError, match="active borrow"):
            first.answer.count_messages("s", "u")
        with models.ask() as second:
            assert first.embedding is second.embedding
            assert len(backend.loaded) == 3
        with models.speech() as speech:
            assert backend.closed == ["answer", "reranker", "embedding"]
            assert speech.transcribe(np.zeros(2)).language == "ja"
        with pytest.raises(ModelRuntimeError, match="active borrow"):
            speech.transcribe(np.zeros(2))
        gc.collect()
        assert all(ref() is None for _, ref in backend.loaded[:3])
        with models.ask() as third:
            assert third.embedding is not first.embedding
            with pytest.raises(ModelRuntimeError, match="active borrow"):
                first.embedding.count_tokens("note")
            assert third.embedding.embed_query("query") == (0.6, 0.8)
    gc.collect()
    assert all(ref() is None for _, ref in backend.loaded)


@pytest.mark.parametrize(("enabled", "qualified"), [(False, True), (True, False), (True, True)])
def test_support_check_only_runs_for_qualified_check_on_group(pinned, monkeypatch, enabled, qualified):
    models, _ = resident_models(pinned, monkeypatch, support=enabled, qualified=qualified)
    try:
        if enabled and not qualified:
            with pytest.raises(ModelRuntimeError, match="lacks its support callback"), models.ask():
                pytest.fail("must fail before lending an ask group without a qualified callback")
            return
        with models.ask() as group:
            check = group.support_check
            if enabled:
                claim = Claim(text="evidence", quote="evidence", source=Citation(file="f.md", location=Location()))
                assert check(claim, "evidence") is True
                assert check(claim, "unrelated") is False
            else:
                assert check is None
        if enabled:
            with pytest.raises(ModelRuntimeError, match="active borrow"):
                check(claim, "evidence")
    finally:
        models.close()
