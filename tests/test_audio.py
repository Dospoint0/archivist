"""Audio conversion and adapter contract tests; no models or GPU required."""

import os
import subprocess
import sys
import wave
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import av
import numpy as np
import pytest
from pydantic import ValidationError

from archivist.convert.audio import (
    AudioText,
    Segment,
    Transcription,
    convert_audio,
    open_faster_whisper,
    open_pywhispercpp,
)
from archivist.errors import ConversionError


@dataclass
class FakeModel:
    result: Transcription
    model_id: str = "fake-local"
    pcm: np.ndarray | None = None

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        self.pcm = pcm
        return self.result


def _write_wave(path: Path, samples: np.ndarray, rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(samples.shape[1] if samples.ndim == 2 else 1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.astype("<i2").tobytes())


def test_resamples_stereo_with_tail_and_formats_transcription(tmp_path):
    path = tmp_path / "interview.wav"
    samples = np.zeros((4800, 2), dtype=np.int16)
    samples[600:4200, 1] = -16384  # right channel only; catches dropping that channel
    _write_wave(path, samples, rate=48_000)
    model = FakeModel(
        Transcription(
            language="fr",
            segments=(
                Segment(start=360062.9, text=" très\t tard\n"),
                Segment(start=1.999, text=" bonjour\n  à tous  "),
                Segment(start=1.999, text=" deuxième "),
                Segment(start=0.0, text=" \t\n "),
                Segment(start=1.1, text="avant"),
            ),
        )
    )

    assert convert_audio(path, model) == AudioText(
        body=("[00:00:01] avant\n[00:00:01] bonjour à tous\n"
              "[00:00:01] deuxième\n[100:01:02] très tard\n"),
        model="fake-local",
        language="fr",
        pages_without_text=(),
    )
    pcm = model.pcm
    assert pcm is not None
    assert pcm.dtype == np.float32
    assert pcm.flags.c_contiguous
    assert pcm.shape == (1600,)  # 0.1 s; short without flushing the resampler
    assert pcm[50] == pcm[-50] == 0.0
    assert -1.0 <= pcm.min() < -0.1
    assert pcm.max() <= 1.0


@pytest.mark.parametrize(
    ("samples", "rate"), [(1, 48_000), (7, 48_000), (30, 48_000), (68, 48_000), (3, 8_000)]
)
def test_tiny_resampled_clip_preserves_duration_and_signal(tmp_path, samples, rate):
    # The resampler emits nothing for these even after a flush; valid tiny audio
    # must still reach the model with its own duration.
    path = tmp_path / "short.wav"
    _write_wave(path, np.full(samples, 8192, dtype=np.int16), rate=rate)
    model = FakeModel(Transcription(language="en", segments=()))
    convert_audio(path, model)
    expected = -(-samples * 16_000 // rate)
    assert model.pcm is not None, (samples, rate)
    assert model.pcm.shape == (expected,), (samples, rate, model.pcm.shape)
    # Input is a constant 0.25; edges ring against the silence padding.
    assert model.pcm.min() > 0.05, (samples, rate, model.pcm)
    assert model.pcm.max() < 0.35, (samples, rate, model.pcm)


def _write_float_wave(path: Path, data: np.ndarray, rate: int, layout: str) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("pcm_f32le", rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(data, format="flt", layout=layout)
        frame.sample_rate = rate
        for packet in stream.encode(frame) + stream.encode(None):
            container.mux(packet)


@pytest.mark.parametrize("bad_sample", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    ("rate", "layout", "samples", "index"),
    [(16_000, "mono", 100, 20), (48_000, "stereo", 30, 59), (44_100, "stereo", 5000, 1)],
)
def test_nonfinite_float_samples_are_conversion_errors(
    tmp_path, bad_sample, rate, layout, samples, index
):
    path = tmp_path / "float.wav"
    channels = 2 if layout == "stereo" else 1
    data = np.zeros((1, samples * channels), dtype=np.float32)
    data[0, index] = bad_sample  # interleaved; odd index is the right channel
    _write_float_wave(path, data, rate, layout)
    model = FakeModel(Transcription(language="en", segments=()))
    with pytest.raises(ConversionError, match="Non-finite audio samples.*float.wav"):
        convert_audio(path, model)
    assert model.pcm is None


def test_finite_float_samples_are_clipped_not_rejected(tmp_path):
    path = tmp_path / "loud.wav"
    _write_float_wave(path, np.full((1, 1600), 3.0, dtype=np.float32), 16_000, "mono")
    model = FakeModel(Transcription(language="en", segments=()))
    convert_audio(path, model)
    np.testing.assert_array_equal(model.pcm, np.ones(1600, dtype=np.float32))


@pytest.fixture
def ffmpeg_errors():
    # PyAV disables FFmpeg logging by default; enable it to observe the refusal.
    previous = av.logging.get_level()
    av.logging.set_level(av.logging.ERROR)
    try:
        with av.logging.Capture() as logs:
            yield logs
    finally:
        av.logging.set_level(previous)


def test_concat_cannot_open_a_secondary_file(tmp_path, ffmpeg_errors):
    secondary = tmp_path / "secondary.wav"
    _write_wave(secondary, np.full(800, 8192, dtype=np.int16))
    path = tmp_path / "references.ffconcat"
    path.write_text("ffconcat version 1.0\nfile 'secondary.wav'\n")
    model = FakeModel(Transcription(language="en", segments=()))
    with pytest.raises(ConversionError, match=path.name):
        convert_audio(path, model)
    messages = [message for _, _, message in ffmpeg_errors]
    assert any(m.startswith("Protocol 'file' not on whitelist") for m in messages), messages
    assert model.pcm is None
    # The same file is decodable when FFmpeg may open the secondary file itself,
    # so the failure above is the whitelist, not a malformed playlist.
    with av.open(str(path)) as container:
        assert sum(frame.samples for frame in container.decode(audio=0)) == 800


def test_first_audio_stream_and_no_speech(tmp_path):
    path = tmp_path / "two-streams.mkv"
    with av.open(str(path), "w") as container:
        for value in (8192, -8192):
            stream = container.add_stream("pcm_s16le", rate=16_000, layout="mono")
            # Both streams must be declared before muxing the first packet.
            stream.metadata["title"] = str(value)
        for stream, value in zip(container.streams.audio, (8192, -8192), strict=True):
            frame = av.AudioFrame.from_ndarray(
                np.full((1, 1600), value, dtype=np.int16), format="s16", layout="mono"
            )
            frame.sample_rate = 16_000
            frame.pts = 0
            for packet in stream.encode(frame) + stream.encode(None):
                container.mux(packet)

    model = FakeModel(Transcription(language="en", segments=()))
    assert convert_audio(str(path), model).body == ""
    np.testing.assert_array_equal(model.pcm, np.full(1600, 0.25, dtype=np.float32))


@pytest.mark.parametrize("kind", ["missing", "invalid", "empty", "video-only"])
def test_bad_audio_names_source_and_never_calls_model(tmp_path, kind):
    path = tmp_path / f"{kind}.wav"
    if kind == "empty":
        _write_wave(path, np.array([], dtype=np.int16))
    elif kind == "invalid":
        path.write_bytes(b"not audio")
    elif kind == "video-only":
        path = path.with_suffix(".mkv")
        with av.open(str(path), "w") as container:
            stream = container.add_stream("ffv1", rate=25, width=16, height=16)
            frame = av.VideoFrame.from_ndarray(
                np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame) + stream.encode(None):
                container.mux(packet)
    model = FakeModel(Transcription(language="en", segments=()))
    with pytest.raises(ConversionError, match=path.name):
        convert_audio(path, model)
    assert model.pcm is None


@pytest.mark.parametrize("start", [-1.0, float("inf"), float("nan"), "1"])
def test_invalid_timestamps_rejected(start):
    with pytest.raises(ValidationError):
        Segment(start=start, text="example")


def test_common_object_validation():
    with pytest.raises(ValidationError):
        Segment(start=0.0, text="hi", extra=True)
    with pytest.raises(ValidationError):
        Transcription(language="en", segments=[])
    for language in ("", "EN", " en "):
        with pytest.raises(ValidationError):
            Transcription(language=language, segments=())
    with pytest.raises(ValidationError):
        Segment(start=0.0, text="hi").start = 1.0


def test_faster_whisper_local_cuda_and_lazy_segment_error(tmp_path, monkeypatch):
    fake = ModuleType("faster_whisper")
    calls = []
    pcm = np.zeros(1600, dtype=np.float32)
    cuda_error = RuntimeError("CUDA inference failed")

    class WhisperModel:
        def __init__(self, path, *, files, **kwargs):
            assert files.pop("tokenizer.json") == b"{}"
            assert files["model.bin"].read() == b"weights"
            self.model = SimpleNamespace(device="cuda", device_index=[0])
            calls.append((path, kwargs))

        def transcribe(self, samples, **kwargs):
            assert samples is pcm
            assert kwargs == {"task": "transcribe", "language": None, "vad_filter": False}

            def segments():
                yield SimpleNamespace(start=2.5, text="hola")
                if len(calls) > 1:
                    raise cuda_error

            return segments(), SimpleNamespace(language="ES")

    fake.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    with pytest.raises(ConversionError, match="local model directory"):
        open_faster_whisper(tmp_path / "tiny", model_id="fw")
    with pytest.raises(ConversionError, match="tokenizer.json"):
        open_faster_whisper(tmp_path, model_id="fw")
    assert calls == []

    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.bin").write_bytes(b"weights")
    model = open_faster_whisper(tmp_path, model_id="fw", compute_type="int8_float16")
    assert calls == [(str(tmp_path), dict(
        local_files_only=True, device="cuda", device_index=0, compute_type="int8_float16"
    ))]
    assert model.model_id == "fw"
    assert model.transcribe(pcm) == Transcription(
        language="es", segments=(Segment(start=2.5, text="hola"),)
    )
    open_faster_whisper(tmp_path, model_id="default")
    assert calls[-1][1]["compute_type"] == "float16"
    with pytest.raises(ConversionError, match="CUDA inference failed") as failure:
        model.transcribe(pcm)
    assert failure.value.__cause__ is cuda_error


@pytest.mark.parametrize("telemetry_setting", [None, "0"])
def test_faster_whisper_disables_telemetry_before_eager_onnx_import(
    tmp_path, telemetry_setting
):
    if sys.platform != "linux" or find_spec("onnxruntime") is None:
        pytest.skip("requires the Linux ONNX Runtime dependency")
    home, cache = tmp_path / "home", tmp_path / "cache"
    home.mkdir()
    cache.mkdir()
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.bin").write_bytes(b"fake weights")
    # Simulate an eager import in a dependency, with the real ONNX Runtime.
    # Start a fresh interpreter because its native import side effects run once.
    (tmp_path / "faster_whisper.py").write_text(
        "from os import environ\n"
        "from types import SimpleNamespace\n"
        "assert environ.get('CUDA_CACHE_DISABLE') == '1'\n"
        "import onnxruntime\n"
        "class WhisperModel:\n"
        "    def __init__(self, path, **kwargs):\n"
        "        assert kwargs['device'] == 'cuda'\n"
        "        self.model = SimpleNamespace(device='cuda', device_index=[0])\n"
        "    def transcribe(self, pcm, *, task, language, vad_filter):\n"
        "        assert not vad_filter\n"
        "        return iter(()), SimpleNamespace(language='en')\n"
    )
    env = {
        **os.environ,
        "HOME": str(home),
        "XDG_CACHE_HOME": str(cache),
        "CUDA_CACHE_DISABLE": "0",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    env.pop("ORT_DISABLE_TELEMETRY", None)
    if telemetry_setting is not None:
        env["ORT_DISABLE_TELEMETRY"] = telemetry_setting
    probe = subprocess.run(
        [sys.executable, "-B", "-c", """
import os, sys
import numpy as np
from archivist.convert.audio import open_faster_whisper
assert 'faster_whisper' not in sys.modules
assert 'onnxruntime' not in sys.modules
model = open_faster_whisper('.', model_id='local')
assert model.transcribe(np.zeros(1600, dtype=np.float32)).language == 'en'
import faster_whisper, onnxruntime
assert faster_whisper.onnxruntime is onnxruntime
assert os.environ['ORT_DISABLE_TELEMETRY'] == '1'
"""],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert list(home.rglob("*")) + list(cache.rglob("*")) == []


def test_faster_whisper_cannot_fetch_tokenizer_if_local_file_disappears(
    tmp_path, monkeypatch
):
    binding = pytest.importorskip("faster_whisper.transcribe")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"local-tokenizer")
    (tmp_path / "model.bin").write_bytes(b"local-weights")
    (tmp_path / "vocabulary.json").write_text("[]")
    (tmp_path / "config.json").write_text("{}")
    seen = []

    def native_model(path, *, files, device, **kwargs):
        assert path == str(tmp_path) and device == "cuda"
        assert {name: stream.read() for name, stream in files.items()} == {
            "model.bin": b"local-weights",
            "vocabulary.json": b"[]",
            "config.json": b"{}",
        }
        assert tokenizer.resolve() == tmp_path.resolve() / "tokenizer.json"
        tokenizer.unlink()
        return SimpleNamespace(is_multilingual=True, device="cuda", device_index=[0])

    def from_buffer(data):
        seen.append(data)
        return object()

    def unexpected(*args):
        pytest.fail(f"must use supplied local tokenizer bytes, not {args!r}")

    monkeypatch.setattr(binding.ctranslate2.models, "Whisper", native_model)
    monkeypatch.setattr(binding.tokenizers, "Tokenizer", SimpleNamespace(
        from_buffer=from_buffer, from_file=unexpected, from_pretrained=unexpected
    ))
    assert open_faster_whisper(tmp_path, model_id="local").model_id == "local"
    assert seen == [b"local-tokenizer"]


@pytest.mark.parametrize("include_preprocessor", [False, True])
def test_faster_whisper_exact_pinned_files_device_and_close(
    tmp_path, monkeypatch, include_preprocessor,
):
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("requires Linux file-descriptor paths")
    binding = pytest.importorskip("faster_whisper.transcribe")
    directory = tmp_path / "nominal"
    if not include_preprocessor:
        directory.mkdir()
        (directory / "tokenizer.json").write_bytes(b"unverified tokenizer")
        (directory / "preprocessor_config.json").write_text('{"sampling_rate": 8000}')
        (directory / "vocabulary.json").write_bytes(b"unverified vocabulary")
    verified = {name: tmp_path / name for name in ("tokenizer.json", "model.bin", "config.json")}
    verified["tokenizer.json"].write_bytes(b"verified tokenizer")
    verified["model.bin"].write_bytes(b"verified weights")
    verified["config.json"].write_bytes(b"verified config")
    if include_preprocessor:
        preprocessor = tmp_path / "preprocessor_config.json"
        preprocessor.write_text('{"sampling_rate": 12000}')
        verified["preprocessor_config.json"] = preprocessor
    unloaded, streams, rates = [], [], []

    def native_model(path, *, files, device, device_index, **kwargs):
        assert (path, device, device_index) == (str(directory), "cuda", 3)
        assert {name: stream.read() for name, stream in files.items()} == {
            "model.bin": b"verified weights",
            "config.json": b"verified config",
        }
        streams.extend(files.values())
        return SimpleNamespace(
            device="cuda", device_index=[3], unload_model=lambda: unloaded.append(True),
        )

    def from_buffer(data):
        assert data == b"verified tokenizer"
        return object()

    def unexpected(*args):
        pytest.fail(f"unexpected tokenizer fallback: {args!r}")

    class FeatureExtractor(binding.FeatureExtractor):
        def __init__(self, sampling_rate=16000):
            rates.append(sampling_rate)
            super().__init__(sampling_rate=sampling_rate)

    monkeypatch.setattr(binding.ctranslate2.models, "Whisper", native_model)
    monkeypatch.setattr(binding.tokenizers, "Tokenizer", SimpleNamespace(
        from_buffer=from_buffer, from_file=unexpected, from_pretrained=unexpected,
    ))
    monkeypatch.setattr(binding, "FeatureExtractor", FeatureExtractor)
    source = verified["model.bin"]
    with source.open("rb") as weights:
        source.unlink()
        source.write_bytes(b"replaced weights")
        descriptor = Path(f"/proc/self/fd/{weights.fileno()}")
        verified["model.bin"] = descriptor
        model = open_faster_whisper(directory, model_id="pinned", device_index=3, files=verified)
        assert weights.read() == b"verified weights"
    assert verified["model.bin"] == descriptor
    assert rates == [12000 if include_preprocessor else 16000]
    assert streams and all(stream.closed for stream in streams)
    assert unloaded == []
    model.close()
    model.close()
    assert unloaded == [True]
    with pytest.raises(ConversionError, match="closed"):
        model.transcribe(np.zeros(1600, dtype=np.float32))


@pytest.mark.parametrize("opener", [open_faster_whisper, open_pywhispercpp])
@pytest.mark.parametrize("device_index", [-1, True])
def test_speech_opener_rejects_invalid_cuda_ordinal(tmp_path, opener, device_index):
    with pytest.raises(ConversionError, match="device_index"):
        opener(tmp_path / "unopened", model_id="local", device_index=device_index)


@pytest.mark.parametrize("device,indices", [("cpu", [2]), ("cuda", [0]), ("cuda", [2, 3])])
def test_faster_whisper_unloads_unexpected_placement(tmp_path, monkeypatch, device, indices):
    fake = ModuleType("faster_whisper")
    unloaded, streams = [], []

    def load(path, *, files, **kwargs):
        assert (kwargs["device"], kwargs["device_index"]) == ("cuda", 2)
        streams.append(files["model.bin"])
        return SimpleNamespace(model=SimpleNamespace(
            device=device, device_index=indices, unload_model=lambda: unloaded.append(True),
        ))

    fake.WhisperModel = load
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.bin").write_bytes(b"weights")
    with pytest.raises(ConversionError, match="Requested CUDA device 2") as failure:
        open_faster_whisper(tmp_path, model_id="wrong-device", device_index=2)
    assert f"device={device!r}, device_index={indices!r}" in str(failure.value)
    assert unloaded == [True]
    assert len(streams) == 1 and streams[0].closed


def test_faster_whisper_cuda_load_error(tmp_path, monkeypatch):
    fake = ModuleType("faster_whisper")
    cuda_error = RuntimeError("missing CUDA runtime")

    def broken(*args, **kwargs):
        raise cuda_error

    fake.WhisperModel = broken
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.bin").write_bytes(b"weights")
    with pytest.raises(ConversionError, match="missing CUDA runtime") as failure:
        open_faster_whisper(tmp_path, model_id="fw")
    assert failure.value.__cause__ is cuda_error


class FakeCpp(ModuleType):
    WHISPER_SAMPLING_GREEDY = object()

    def __init__(self, path, pcm):
        super().__init__("_pywhispercpp")
        self.context = object()
        self.path = path
        self.pcm = pcm
        self.log = None
        self.gpu = True
        self.requested_device = 0
        self.initialized_device = 0
        self.gpu_init_failed = False
        self.report_no_gpu = False
        self.status = 0
        self.language_id = 2
        self.freed = []

    def whisper_context_default_params(self):
        assert os.environ.get("CUDA_CACHE_DISABLE") == "1"
        return SimpleNamespace(use_gpu=False)

    def whisper_log_set(self, callback):
        self.log = callback

    def whisper_init_from_file_with_params(self, path, params):
        assert path == str(self.path)
        assert params.use_gpu is True
        assert params.gpu_device == self.requested_device
        self.log(2, f"whisper_init_from_file_with_params_no_state: loading model from '{path}'\n")
        if self.gpu:
            self.log(2, f"whisper_backend_init_gpu: using CUDA{self.initialized_device} backend\n")
        if self.report_no_gpu:
            self.log(2, "whisper_backend_init_gpu: no GPU found\n")
        if self.gpu_init_failed:
            self.log(4, "whisper_backend_init_gpu: failed to initialize CUDA0 backend\n")
        return self.context

    def whisper_full_default_params(self, strategy):
        assert strategy is self.WHISPER_SAMPLING_GREEDY
        return SimpleNamespace()

    def whisper_full(self, ctx, params, pcm, size):
        assert ctx is self.context and ctx not in self.freed
        assert params.language == ""  # unset language means auto in the native call
        assert params.detect_language is False
        assert params.translate is False
        assert pcm is self.pcm and size == pcm.size
        return self.status

    def whisper_full_lang_id(self, ctx):
        assert ctx is self.context
        return self.language_id

    def whisper_lang_str(self, language_id):
        return "de" if language_id == 2 else None

    def whisper_full_n_segments(self, ctx):
        assert ctx is self.context
        return 1

    def whisper_full_get_segment_t0(self, ctx, index):
        assert ctx is self.context and index == 0
        return 321

    def whisper_full_get_segment_text(self, ctx, index):
        assert ctx is self.context and index == 0
        return "grüß dich".encode()

    def whisper_free(self, ctx):
        self.freed.append(ctx)


def test_pywhispercpp_local_auto_language_and_transcription_errors(tmp_path, monkeypatch):
    path = tmp_path / "ggml.bin"
    pcm = np.zeros(1600, dtype=np.float32)
    fake = FakeCpp(path, pcm)
    monkeypatch.setenv("CUDA_CACHE_DISABLE", "0")
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
    with pytest.raises(ConversionError, match="existing local model file"):
        open_pywhispercpp(path, model_id="cpp")
    path.touch()

    model = open_pywhispercpp(path, model_id="cpp")
    assert fake.log is None
    assert model.model_id == "cpp"
    assert model.transcribe(pcm) == Transcription(
        language="de", segments=(Segment(start=3.21, text="grüß dich"),)
    )
    fake.language_id = -1
    with pytest.raises(ConversionError, match="did not report a detected language"):
        model.transcribe(pcm)
    fake.status = -7
    with pytest.raises(ConversionError, match="whisper_full returned -7") as failure:
        model.transcribe(pcm)
    assert isinstance(failure.value.__cause__, RuntimeError)


def test_pywhispercpp_pinned_model_ordinal_and_close(tmp_path, monkeypatch):
    if not Path("/proc/self/fd").is_dir():
        pytest.skip("requires Linux file-descriptor paths")
    asset = tmp_path / "ggml.bin"
    asset.write_bytes(b"verified ggml")
    pcm = np.zeros(1600, dtype=np.float32)
    with asset.open("rb") as weights:
        pinned = Path(f"/proc/self/fd/{weights.fileno()}")
        asset.unlink()
        fake = FakeCpp(pinned, pcm)
        fake.requested_device = fake.initialized_device = 2
        original_init = fake.whisper_init_from_file_with_params

        def init(path, params):
            assert Path(path).read_bytes() == b"verified ggml"
            return original_init(path, params)

        fake.whisper_init_from_file_with_params = init
        monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
        model = open_pywhispercpp(pinned, model_id="pinned", device_index=2)
    assert model.transcribe(pcm).language == "de"
    assert fake.freed == []
    model.close()
    model.close()
    assert fake.freed == [fake.context]
    with pytest.raises(ConversionError, match="closed"):
        model.transcribe(pcm)


def test_pywhispercpp_rejects_wrong_cuda_ordinal(tmp_path, monkeypatch):
    path = tmp_path / "ggml.bin"
    path.touch()
    fake = FakeCpp(path, None)
    fake.requested_device = 2
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
    with pytest.raises(ConversionError, match="did not initialize CUDA device 2"):
        open_pywhispercpp(path, model_id="cpp", device_index=2)
    assert fake.freed == [fake.context]


@pytest.mark.parametrize("gpu_found", [False, True])
def test_pywhispercpp_rejects_cpu_fallback(tmp_path, monkeypatch, gpu_found):
    path = tmp_path / "ggml.bin"
    path.touch()
    fake = FakeCpp(path, None)
    fake.gpu = gpu_found
    fake.gpu_init_failed = gpu_found
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
    with pytest.raises(ConversionError, match="did not initialize CUDA") as failure:
        open_pywhispercpp(path, model_id="cpp")
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert fake.log is None
    assert fake.freed == [fake.context]


@pytest.mark.parametrize(
    "spoof",
    [
        "whisper_backend_init_gpu: using CUDA0 backend",
        "x\nwhisper_backend_init_gpu: using CUDA0 backend\n",
        "\nwhisper_backend_init_gpu: using CUDA0 backend",
    ],
)
def test_pywhispercpp_cuda_record_cannot_be_spoofed_by_model_path(tmp_path, monkeypatch, spoof):
    folder = tmp_path / spoof
    folder.mkdir()
    path = folder / "ggml.bin"
    path.touch()
    fake = FakeCpp(path, None)
    fake.gpu = False
    fake.report_no_gpu = True
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
    with pytest.raises(ConversionError, match="did not initialize CUDA"):
        open_pywhispercpp(path, model_id="cpp")
    assert fake.freed == [fake.context]

    # Without the failure record the spoofed path alone still is not CUDA.
    fake.report_no_gpu = False
    fake.freed.clear()
    with pytest.raises(ConversionError, match="did not initialize CUDA"):
        open_pywhispercpp(path, model_id="cpp")
    assert fake.freed == [fake.context]


@pytest.mark.parametrize(
    "record",
    [
        "whisper_backend_init_gpu: using CUDA0 backend\n\n",
        "whisper_backend_init_gpu: using CUDA0 backend\r\n",
        " whisper_backend_init_gpu: using CUDA0 backend\n",
        "whisper_backend_init_gpu: using CUDA0 backend\nwhisper_backend_init: no GPU found\n",
    ],
)
def test_pywhispercpp_requires_exact_cuda_record(tmp_path, monkeypatch, record):
    path = tmp_path / "ggml.bin"
    path.touch()
    fake = FakeCpp(path, None)
    fake.gpu = False
    original = fake.whisper_init_from_file_with_params

    def init(model_path, params):
        fake.log(2, record)
        return original(model_path, params)

    fake.whisper_init_from_file_with_params = init
    monkeypatch.setitem(sys.modules, "_pywhispercpp", fake)
    with pytest.raises(ConversionError, match="did not initialize CUDA"):
        open_pywhispercpp(path, model_id="cpp")
    assert fake.freed == [fake.context]
