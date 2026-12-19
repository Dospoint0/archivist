"""Runtime review regressions: no network, CUDA, or real model weights."""

from __future__ import annotations

import os
import struct
import sys
import threading
import traceback
import urllib.error
import urllib.request
import uuid
from array import array
from email.message import Message
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from archivist.runtime import (
    LlamaCppBackend,
    ModelRuntimeError,
    ModelSetupError,
    ModelStore,
    VerifiedArtifact,
    download_models,
    plan_downloads,
    verify_model_files,
)
from test_runtime import (
    ARTIFACTS,
    GPU,
    HEADER,
    PROFILES,
    FakeLlama,
    FakeTransport,
    _artifact,
    _consent,
    _dev_store,
    _empty_app_store,
    _manager,
    _settings,
    _verified,
    fake_gpu,
    store,
)


@pytest.mark.parametrize("path", [".download.lock", ".GPU.LOCK", "downloads.MD/a", ".Staging/a"])
def test_reserved_paths_cannot_be_planned_or_written(tmp_path, path):
    artifact = _artifact(path, b"x")
    store = _empty_app_store(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        plan_downloads(store, (artifact,), purpose="setup")
    ordinary = plan_downloads(store, (_artifact("other.gguf", b"x"),), purpose="setup")
    forged = ordinary.model_copy(update={"files": (artifact,)})
    transport = FakeTransport()
    with pytest.raises(ValueError, match="reserved"):
        _consent(forged)
    forged_consent = _consent(ordinary).model_copy(update={"plan": forged})
    with pytest.raises(ModelSetupError, match="reserved"):
        download_models(forged, forged_consent, transport=transport)
    assert not store.root.exists() and not transport.urls


def test_ledger_reuses_reservation_with_a_literal_pipe_in_url(tmp_path):
    store = _dev_store(tmp_path)
    data = b"example"
    ordinary = _artifact("file.gguf", data)
    artifact = type(ordinary)(**{**ordinary.model_dump(), "url": ordinary.url + "|tail"})
    plan = plan_downloads(store, (artifact,), purpose=r"bench \| pipe")
    download_models(plan, _consent(plan), transport=lambda _: (data,))
    ledger = store.root / "DOWNLOADS.md"
    first = ledger.read_text()
    assert artifact.url.replace("|", r"\|") in first
    (store.root / artifact.path).unlink()
    download_models(plan, _consent(plan), transport=lambda _: (data,))
    assert ledger.read_text() == first


@pytest.mark.parametrize("url", ["https://[bad", "https://example.invalid:other/a"])
def test_malformed_ledger_url_is_a_typed_hard_stop(tmp_path, url):
    store = _dev_store(tmp_path, HEADER + f"| old.gguf | {url} | 1 | bench |\n")
    plan = plan_downloads(store, (_artifact("file.gguf", b"1"),), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls


def test_ledger_keeps_the_leading_space_of_a_file_name(tmp_path):
    store = _dev_store(tmp_path)
    data = b"sample"
    ordinary = _artifact("named.gguf", data)
    artifact = type(ordinary)(**{**ordinary.model_dump(), "path": " named.gguf"})
    plan = plan_downloads(store, (artifact,), purpose="setup")
    download_models(plan, _consent(plan), transport=lambda _: (data,))
    ledger = store.root / "DOWNLOADS.md"
    first = ledger.read_text()
    assert "|  named.gguf |" in first
    (store.root / artifact.path).unlink()
    download_models(plan, _consent(plan), transport=lambda _: (data,))
    assert ledger.read_text() == first


def test_indented_table_data_cannot_hide_before_the_ledger_table(tmp_path):
    store = _dev_store(tmp_path, "  | misplaced table line |\n" + HEADER)
    plan = plan_downloads(store, (_artifact("file.gguf", b"x"),), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls


def test_directory_at_accounting_excluded_lock_path_is_a_hard_stop(tmp_path):
    store = _dev_store(tmp_path)
    gpu_lock = store.root / ".gpu.lock"
    gpu_lock.unlink()
    gpu_lock.mkdir()
    (gpu_lock / "untracked.gguf").write_bytes(b"123")
    plan = plan_downloads(store, (_artifact("file.gguf", b"x"),), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match=r"hard stop.*\.gpu\.lock"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls
    assert (store.root / "DOWNLOADS.md").read_text() == HEADER


@pytest.mark.parametrize("copy_store", [False, True])
def test_developer_store_cannot_be_forged_or_relocated(tmp_path, copy_store):
    actual = _dev_store(tmp_path)
    elsewhere = tmp_path / "elsewhere" / "models"
    elsewhere.mkdir(parents=True)
    (elsewhere / "DOWNLOADS.md").write_text(HEADER)
    if copy_store:
        forged = actual.model_copy(update={"root": elsewhere})
    else:
        forged = ModelStore(root=elsewhere, mode="developer_repo")
    plan = plan_downloads(forged, (_artifact("file.gguf", b"x"),), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop.*resolve the developer repository"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls and not (elsewhere / ".download.lock").exists()


def test_resolved_developer_store_refuses_directory_replacement(tmp_path):
    store = _dev_store(tmp_path)
    plan = plan_downloads(store, (_artifact("file.gguf", b"x"),), purpose="bench")
    store.root.rename(tmp_path / "moved")
    store.root.mkdir()
    (store.root / "DOWNLOADS.md").write_text(HEADER)
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop.*directory changed"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls and not (store.root / ".download.lock").exists()


def test_app_data_cannot_disable_accounting_for_checkout_models(tmp_path, monkeypatch):
    import archivist.runtime as runtime

    monkeypatch.setattr(runtime, "__file__", str(tmp_path / "archivist" / "runtime.py"))
    store = ModelStore(root=tmp_path / "models" / "nested", mode="app_data")
    plan = plan_downloads(store, (_artifact("file.gguf", b"x"),), purpose="bench")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError, match="hard stop.*require developer accounting"):
        download_models(plan, _consent(plan), transport=transport)
    assert not transport.urls and not (tmp_path / "models").exists()


def test_memoryview_is_bounded_in_bytes_not_elements(tmp_path):
    store = _empty_app_store(tmp_path)
    artifact = _artifact("file.gguf", b"1")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    closed = []

    def body(_):
        try:
            yield memoryview(array("I", [0]))
            pytest.fail("the declared byte limit was already exceeded")
        finally:
            closed.append(True)

    with pytest.raises(ModelSetupError, match="more than the expected 1 bytes"):
        download_models(plan, _consent(plan), transport=body)
    assert closed == [True] and not (store.root / artifact.path).exists()
    assert not list((store.root / ".staging").iterdir())


@pytest.mark.parametrize("swapped", ["root", "folder", ".staging", ".download.lock"])
def test_store_swap_during_transport_fails_closed(tmp_path, swapped):
    store = _empty_app_store(tmp_path)
    artifact = _artifact("folder/file.gguf", b"contents")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    moved = tmp_path / "moved"

    def transport(_):
        path = store.root if swapped == "root" else store.root / swapped
        path.rename(moved)
        path.symlink_to(decoy)
        yield b"contents"

    with pytest.raises(ModelSetupError):
        download_models(plan, _consent(plan), transport=transport)
    assert not list(decoy.iterdir())
    assert not (store.root / artifact.path).exists()
    if swapped in ("folder", ".staging"):
        assert not list(moved.iterdir())


def test_symlinked_app_data_store_is_not_written(tmp_path):
    store = _empty_app_store(tmp_path)
    store.root.parent.mkdir()
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    store.root.symlink_to(decoy)
    plan = plan_downloads(store, (_artifact("new.gguf", b"x"),), purpose="setup")
    transport = FakeTransport()
    with pytest.raises(ModelSetupError):
        download_models(plan, _consent(plan), transport=transport)
    assert (transport.urls, list(decoy.iterdir())) == ([], [])


def test_cannot_return_a_prior_artifact_changed_by_the_next_transfer(tmp_path):
    store = _empty_app_store(tmp_path)
    first, second = _artifact("a.gguf", b"a"), _artifact("b.gguf", b"b")
    plan = plan_downloads(store, (first, second), purpose="setup")

    def transport(url):
        if url == second.url:
            (store.root / first.path).write_bytes(b"c")
            yield b"b"
        else:
            yield b"a"

    with pytest.raises(ModelSetupError, match="a.gguf.*SHA-256"):
        download_models(plan, _consent(plan), transport=transport)


@pytest.mark.parametrize("redirect,approved", [
    ("https://cas-bridge.xethub.hf.co/signed", True),
    ("https://external.invalid/download", False),
    ("https://cas-bridge.xethub.hf.co.external.invalid/file", False),
    ("https://anonymous@huggingface.co/file", False),
    ("https://huggingface.co:444/file", False),
    ("http://huggingface.co/file", False),
])
def test_default_transport_has_scoped_redirects_and_no_ambient_proxy(
    tmp_path, monkeypatch, redirect, approved,
):
    artifact = _artifact("file.gguf", b"x")
    plan = plan_downloads(_empty_app_store(tmp_path), (artifact,), purpose="setup")
    monkeypatch.setenv("https_proxy", "https://unused-proxy.invalid")

    class Response:
        status = 200
        headers = Message()

        def geturl(self):
            return redirect

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, _limit):
            data, self.data = self.data, b""
            return data

        data = b"x"

    def opener(*handlers):
        proxy, = (handler for handler in handlers if isinstance(handler, urllib.request.ProxyHandler))
        assert proxy.proxies == {}
        redirects, = (handler for handler in handlers
                      if isinstance(handler, urllib.request.HTTPRedirectHandler))

        def open_fake(request, timeout):
            assert request.full_url == artifact.url
            follow = redirects.redirect_request(request, None, 302, "Found", {}, redirect)
            assert follow.full_url == redirect
            assert dict(follow.header_items()) == {
                "User-agent": "archivist-model-setup", "Accept-encoding": "identity",
            }
            return Response()

        return SimpleNamespace(open=open_fake)

    monkeypatch.setattr(urllib.request, "build_opener", opener)
    if approved:
        assert download_models(plan, _consent(plan))[0].artifact == artifact
    else:
        with pytest.raises(ModelSetupError, match="refusing model URL"):
            download_models(plan, _consent(plan))


def test_default_transport_does_not_drain_redirect_bodies(tmp_path, monkeypatch):
    artifact = _artifact("file.gguf", b"x")
    plan = plan_downloads(_empty_app_store(tmp_path), (artifact,), purpose="setup")
    redirect = "https://cdn-lfs.huggingface.co/download"
    events = []

    class RedirectBody:
        def read(self, *args):
            pytest.fail("a redirect body has no model bytes")

        def close(self):
            events.append("closed redirect")

    class ArtifactBody:
        status = 200
        headers = Message()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def geturl(self):
            return redirect

        data = b"x"

        def read(self, _limit):
            data, self.data = self.data, b""
            return data

    def opener(*handlers):
        redirects, = (handler for handler in handlers
                      if isinstance(handler, urllib.request.HTTPRedirectHandler))

        def open_fake(request, timeout):
            request.timeout = timeout
            if request.full_url == artifact.url:
                return redirects.http_error_307(request, RedirectBody(), 307, "Redirect",
                                                {"Location": redirect})
            assert events == ["closed redirect"]
            assert request.full_url == redirect
            return ArtifactBody()

        parent = SimpleNamespace(open=open_fake)
        redirects.add_parent(parent)
        return parent

    monkeypatch.setattr(urllib.request, "build_opener", opener)
    assert download_models(plan, _consent(plan))[0].artifact == artifact


class _FakeHTTPBody:
    def __init__(self, url, status, chunks, headers=()):
        self.url, self.status, self.chunks = url, status, iter(chunks)
        self.headers = Message()
        for name, value in headers:
            self.headers[name] = value
        self.reads = 0
        self.closed = False

    def geturl(self):
        return self.url

    def read(self, limit):
        self.reads += 1
        chunk = next(self.chunks, b"")
        if isinstance(chunk, Exception):
            raise chunk
        assert 0 <= len(chunk) <= limit
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


@pytest.mark.parametrize("drop", [TimeoutError("timed out"), b""])
def test_https_resumes_exact_offset_in_one_reserved_staging_file(tmp_path, monkeypatch, drop):
    store = _dev_store(tmp_path)
    artifact = _artifact("file.gguf", b"abcdefg")
    plan = plan_downloads(store, (artifact,), purpose="download test")
    cdn = "https://cas-bridge.xethub.hf.co/example?signed=fixture"
    first = _FakeHTTPBody(cdn, 200, [b"abc", drop], [("Content-Length", "7")])
    second = _FakeHTTPBody(cdn, 206, [b"defg"], [
        ("Content-Range", "bytes 3-6/7"), ("Content-Length", "4"),
    ])
    stages, requests = [], []

    def opener(*handlers):
        redirects, = (handler for handler in handlers
                      if isinstance(handler, urllib.request.HTTPRedirectHandler))

        def open_fake(request, timeout):
            # Each request begins at the pinned source; a fresh CDN URL may
            # be selected by the redirect instead of reusing a signed URL.
            assert request.full_url == artifact.url
            requests.append(request.get_header("Range"))
            request.add_header("Authorization", "fixture-not-forwarded")
            request.add_header("Cookie", "fixture-not-forwarded")
            followed = redirects.redirect_request(request, None, 307, "Redirect", {}, cdn)
            expected = {"User-agent": "archivist-model-setup", "Accept-encoding": "identity"}
            if len(requests) == 2:
                expected["Range"] = "bytes=3-"
            assert dict(followed.header_items()) == expected
            stage, = (store.root / ".staging").iterdir()
            stages.append((stage.name, stage.stat().st_ino))
            ledger = (store.root / "DOWNLOADS.md").read_text()
            assert ledger.count(artifact.url) == 1
            if len(requests) == 2:
                assert first.closed
            return first if len(requests) == 1 else second

        return SimpleNamespace(open=open_fake)

    monkeypatch.setattr(urllib.request, "build_opener", opener)
    result, = download_models(plan, _consent(plan))
    assert result.local_path.read_bytes() == b"abcdefg"
    assert requests == [None, "bytes=3-"]
    assert stages[0] == stages[1] and second.closed
    assert not list((store.root / ".staging").iterdir())


@pytest.mark.parametrize("status,headers,message", [
    (200, [], "did not honor.*range at byte 3"),
    (206, [], "invalid Content-Range"),
    (206, [("Content-Range", "bytes 2-6/7")], "invalid Content-Range"),
    (206, [("Content-Range", "bytes 3-6/8")], "invalid Content-Range"),
    (206, [("Content-Range", "bytes 3-5/7")], "invalid Content-Range"),
    (206, [("Content-Range", "bytes 3-6/7")] * 2, "invalid Content-Range"),
    (206, [("Content-Range", "bytes 3-6/7"), ("Content-Length", "5")], "unexpected Content-Length"),
    (206, [("Content-Range", "bytes 3-6/7"), ("Content-Encoding", "gzip")], "identity encoding"),
])
def test_https_rejects_invalid_range_before_reading_response(
    tmp_path, monkeypatch, status, headers, message,
):
    store = _empty_app_store(tmp_path)
    artifact = _artifact("file.gguf", b"abcdefg")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    first = _FakeHTTPBody(artifact.url, 200, [b"abc", ConnectionResetError()])
    invalid = _FakeHTTPBody(artifact.url, status, [b"defg"], headers)
    responses = iter((first, invalid))
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: SimpleNamespace(
        open=lambda request, timeout: next(responses),
    ))
    with pytest.raises(ModelSetupError, match=message):
        download_models(plan, _consent(plan))
    assert invalid.closed and invalid.reads == 0
    assert not list((store.root / ".staging").iterdir())
    assert not (store.root / artifact.path).exists()


def test_https_retry_budget_exhaustion_does_not_report_signed_location(tmp_path, monkeypatch):
    store = _empty_app_store(tmp_path)
    artifact = _artifact("file.gguf", b"abcdefg")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    cdn = "https://cas-bridge.xethub.hf.co/example?signed=fixture-not-for-logs"
    ranges = []

    def open_fake(request, timeout):
        current_range = request.get_header("Range")
        ranges.append(current_range)
        err = urllib.error.URLError(TimeoutError(cdn))
        if current_range is None:
            return _FakeHTTPBody(cdn, 200, [b"abc", err])
        raise err

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: SimpleNamespace(open=open_fake))
    with pytest.raises(ModelSetupError, match=r"HTTPS model download failed at byte 3 \(TimeoutError\)") as caught:
        download_models(plan, _consent(plan))
    assert ranges == [None, "bytes=3-", "bytes=3-", "bytes=3-"]
    assert "fixture-not-for-logs" not in "".join(traceback.format_exception(caught.value))
    assert not list((store.root / ".staging").iterdir())
    assert not (store.root / artifact.path).exists()


def test_ledger_and_publication_directories_are_synced_in_order(tmp_path, monkeypatch):
    store = _dev_store(tmp_path)
    artifact = _artifact("folder/file.gguf", b"x")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    events = []
    fsync, replace = os.fsync, os.replace

    def sync(fd):
        events.append(("sync", Path(os.readlink(f"/proc/self/fd/{fd}")).name))
        fsync(fd)

    def rename(src, dst, **kwargs):
        events.append(("replace", str(dst)))
        return replace(src, dst, **kwargs)

    def body(_):
        events.append(("transfer", "started"))
        return (b"x",)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", rename)
    download_models(plan, _consent(plan), transport=body)
    ledger = events.index(("replace", "DOWNLOADS.md"))
    started = events.index(("transfer", "started"))
    published = events.index(("replace", "file.gguf"))
    assert ("sync", store.root.name) in events[ledger:started], events
    assert ("sync", "folder") in events[published:], events
    assert ("sync", ".staging") in events[published:], events


def test_publication_sync_failure_does_not_leave_new_usable_file(tmp_path, monkeypatch):
    store = _dev_store(tmp_path)
    artifact = _artifact("folder/file.gguf", b"x")
    plan = plan_downloads(store, (artifact,), purpose="setup")
    sync, replace = os.fsync, os.replace
    published = failed = False

    def rename(src, dst, **kwargs):
        nonlocal published
        replace(src, dst, **kwargs)
        published |= dst == "file.gguf"

    def fail_once(fd):
        nonlocal failed
        if published and not failed:
            failed = True
            raise OSError("simulated directory fsync failure")
        sync(fd)

    monkeypatch.setattr(os, "replace", rename)
    monkeypatch.setattr(os, "fsync", fail_once)
    with pytest.raises(ModelSetupError, match="simulated directory fsync failure"):
        download_models(plan, _consent(plan), transport=lambda _: (b"x",))
    assert not (store.root / artifact.path).exists()
    assert not list((store.root / ".staging").iterdir())
    assert artifact.url in (store.root / "DOWNLOADS.md").read_text()


def _gguf(*, split=False):
    key = b"split.count"
    return struct.pack("<4sIQQ", b"GGUF", 3, 0, int(split)) + (
        struct.pack("<Q", len(key)) + key + struct.pack("<IH", 2, 2) if split else b""
    )


def _new_model(store, data):
    name = "llm/model.gguf"
    artifact = _artifact(name, data)
    (store.root / name).write_bytes(data)
    return verify_model_files(store, (artifact,))


def test_refuses_renamed_split_gguf_before_any_cuda_setup(store, fake_gpu):
    files = _new_model(store, _gguf(split=True))
    with pytest.raises(ModelRuntimeError, match="split GGUF"):
        LlamaCppBackend("fake-rt", {"llm-p": _settings()}).load(PROFILES["llm-p"], files, GPU)
    assert fake_gpu.preloads == []


def test_separate_mtmd_callback_is_captured_and_restored(store, fake_gpu, monkeypatch):
    mtmd = ModuleType("llama_cpp.mtmd_cpp")
    mtmd.callback = None
    mtmd.mtmd_log_set = lambda callback, _: setattr(mtmd, "callback", callback)
    monkeypatch.setitem(sys.modules, mtmd.__name__, mtmd)
    formats = ModuleType("llama_cpp.llama_chat_format")

    class ChatHandler:
        def __init__(self, **kwargs):
            self._exit_stack = SimpleNamespace(close=lambda: None)

        def _init_mtmd_context(self, llama):
            mtmd.callback(1, b"clip_ctx: CLIP using CUDA1 backend\n", None)

    formats.Llava15ChatHandler = formats.Qwen25VLChatHandler = ChatHandler
    fake_gpu.llama_chat_format = formats
    monkeypatch.setitem(sys.modules, formats.__name__, formats)
    settings = _settings(model_path="vlm/model.gguf", projector_path="vlm/mmproj.gguf",
                         chat_handler="Qwen25VLChatHandler")
    handle = LlamaCppBackend("fake-rt", {"vlm-p": settings}).load(
        PROFILES["vlm-p"], _verified(store, "vlm/model.gguf", "vlm/mmproj.gguf"), GPU,
    )
    assert mtmd.callback == fake_gpu.callback == "default-callback"
    handle.close()


def test_load_uses_checked_bytes_and_cuda_identity_not_nvml_ordinal(store, fake_gpu, monkeypatch):
    import ctypes

    identity = uuid.UUID("fb79af25-3290-49b0-9f34-9993fd559aaa")
    gpu_uuid = f"GPU-{identity}"

    class FakeDriver:
        def __init__(self, path):
            assert path == "libcuda.so.1"

        def cuInit(self, flags):
            return 0

        def cuDeviceGetCount(self, pointer):
            pointer._obj.value = 1
            return 0

        def cuDeviceGet(self, pointer, index):
            pointer._obj.value = index
            return 0

        def cuDeviceGetUuid_v2(self, pointer, device):
            pointer._obj[:] = identity.bytes
            return 0

    monkeypatch.setattr(ctypes, "CDLL", FakeDriver)
    class ModelParams(ctypes.Structure):
        _fields_ = [("tensor_buft_overrides", ctypes.c_void_p)]

    class OverridePair(ctypes.Structure):
        _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]

    native = FakeDriver("libcuda.so.1")
    native.ggml_backend_dev_by_name = lambda name: {b"CUDA0": 10}[name]
    native.ggml_backend_dev_buffer_type = lambda device: {10: 20}[device]
    native.ggml_backend_buft_name = lambda buft: {20: b"CUDA0"}[buft]
    fake_gpu.__version__ = "0.3.19"
    fake_gpu.llama_cpp = SimpleNamespace(_lib=native, llama_model_default_params=ModelParams)
    fake_gpu.nvml.devices[1] = (gpu_uuid, 4_000_000_000, (8, 6))
    files = _new_model(store, _gguf())
    log = fake_gpu.load_log

    class NativeLikeLlama(FakeLlama):
        def __init__(self, **options):
            pinned = Path(options["model_path"])
            assert pinned.parent == Path("/proc/self/fd")
            assert pinned.read_bytes() == _gguf()
            assert options["main_gpu"] == 0
            assert options["offload_kqv"] and options["op_offload"]
            defaults = fake_gpu.llama_cpp.llama_model_default_params
            other_defaults = []
            thread = threading.Thread(target=lambda: other_defaults.append(defaults()))
            thread.start()
            thread.join()
            assert other_defaults[0].tensor_buft_overrides is None
            params = defaults()
            override = ctypes.cast(params.tensor_buft_overrides, ctypes.POINTER(OverridePair))
            assert (override[0].pattern, override[0].buft) == (rb"^token_embd\.weight$", 20)
            assert (override[1].pattern, override[1].buft) == (None, None)
            assert defaults().tensor_buft_overrides is None
            super().__init__(fake_gpu, **options)

    fake_gpu.Llama = NativeLikeLlama
    backend = LlamaCppBackend("fake-rt", {"llm-p": _settings()})
    with pytest.raises(ModelRuntimeError, match="no CUDA0 model buffer placement"):
        backend.load(PROFILES["llm-p"], files, gpu_uuid)
    fake_gpu.load_log = log + (
        "loader: CUDA0 model buffer size = 2.00 MiB\n"
        "context: CUDA0 KV buffer size = 1.00 MiB\n"
        "context: CUDA0 compute buffer size = 1.00 MiB\n"
    )
    backend.load(PROFILES["llm-p"], files, gpu_uuid).close()
    encoder_log = fake_gpu.load_log.replace("context: CUDA0 KV buffer size = 1.00 MiB\n", "")
    fake_gpu.load_log = encoder_log
    with pytest.raises(ModelRuntimeError, match="no CUDA0 KV/state buffer placement"):
        backend.load(PROFILES["llm-p"], files, gpu_uuid)
    fake_gpu.load_log = encoder_log + "llama_context: causal_attn   = 0\n"
    backend.load(PROFILES["llm-p"], files, gpu_uuid).close()  # encoders have no KV cache
    fake_gpu.load_log += "loader: CPU_Mapped model buffer size = 1.00 MiB\n"
    with pytest.raises(ModelRuntimeError, match="CPU_Mapped"):
        backend.load(PROFILES["llm-p"], files, gpu_uuid)
    assert fake_gpu.llama_cpp.llama_model_default_params is ModelParams


def test_failed_native_load_cleanup_is_reported_and_poisons_manager(store, fake_gpu, monkeypatch):
    fake_gpu.load_log = "load_tensors: offloaded 20/29 layers to GPU\n"

    def bad_close(self):
        raise ValueError("native release failed")

    monkeypatch.setattr(FakeLlama, "close", bad_close)
    backend = LlamaCppBackend("fake-rt", {"llm-p": _settings()})
    files = tuple(VerifiedArtifact(artifact=file, local_path=store.root / file.path)
                  for file in ARTIFACTS.values())
    manager, _ = _manager(backend=backend, files=files)
    with pytest.raises(ModelRuntimeError, match="cleanup.*native release failed"):
        with manager.ingest("extraction"):
            pytest.fail("partial models must not be borrowed")
    with pytest.raises(ModelRuntimeError, match="unusable"):
        with manager.ingest("extraction"):
            pytest.fail("a cleanup failure may still own GPU resources")
