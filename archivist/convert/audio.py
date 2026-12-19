"""Decode audio in-process and produce timestamped, untranslated companion text."""

from __future__ import annotations

import os
import re
import weakref
from collections.abc import Mapping
from contextlib import ExitStack
from math import floor
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, BinaryIO, Protocol

import av
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from archivist._dependencies import disable_onnx_telemetry
from archivist.convert import ConvertedText
from archivist.errors import ConversionError

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_Language = Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:-[a-z0-9]+)*$")]
_SAMPLE_RATE = 16_000
_FLOAT_FORMATS = frozenset({"flt", "fltp", "dbl", "dblp"})


def _disable_cuda_disk_cache() -> None:
    # Set before native CUDA initialization so the driver does not create
    # ~/.nv/ComputeCache. Keep it set for later or concurrent initialization.
    if os.environ.get("CUDA_CACHE_DISABLE") != "1":
        os.environ["CUDA_CACHE_DISABLE"] = "1"


class Segment(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    start: float = Field(ge=0, allow_inf_nan=False)
    text: str


class Transcription(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    language: _Language
    segments: tuple[Segment, ...]


class AudioText(ConvertedText):
    language: _Language


class SpeechModel(Protocol):
    model_id: str

    def transcribe(self, pcm: np.ndarray) -> Transcription: ...


class ResidentSpeechModel(SpeechModel, Protocol):
    def close(self) -> None: ...


def convert_audio(path: str | os.PathLike[str], model: SpeechModel) -> AudioText:
    """Read the first audio stream and format the model's transcription."""
    transcription = model.transcribe(_decode_audio(os.fspath(path)))
    lines = []
    for segment in sorted(transcription.segments, key=lambda segment: segment.start):
        text = " ".join(segment.text.split())
        if text:
            minutes, seconds = divmod(floor(segment.start), 60)
            hours, minutes = divmod(minutes, 60)
            lines.append(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] {text}\n")
    return AudioText(
        body="".join(lines),
        model=model.model_id,
        language=transcription.language,
    )


def _decode_audio(name: str) -> np.ndarray:
    chunks: list[np.ndarray] = []
    trim_to: int | None = None
    input_samples = 0
    last_frame = None
    try:
        # Read only the supplied file, through Python IO. The empty protocol
        # whitelist stops FFmpeg from opening any other input (even file:), e.g.
        # the entries of an ffconcat playlist or HLS segments.
        with (
            open(name, "rb") as source,
            av.open(source, options={"protocol_whitelist": ""}) as container,
        ):
            if not container.streams.audio:
                raise ConversionError(f"No audio stream in {name!r}")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=_SAMPLE_RATE)
            for frame in container.decode(container.streams.audio[0]):
                if frame.samples:
                    if frame.format.name in _FLOAT_FORMATS and not np.isfinite(
                        frame.to_ndarray()
                    ).all():
                        raise ConversionError(f"Non-finite audio samples in {name!r}")
                    input_samples += frame.samples
                    last_frame = frame
                    chunks.extend(_resample(resampler, frame))
            if not chunks and last_frame is not None:
                # A clip shorter than the filter's startup window can disappear
                # when swresample is flushed. Pad with silence, then keep only the
                # output times falling inside the original clip's duration.
                rate = last_frame.sample_rate
                trim_to = (input_samples * _SAMPLE_RATE + rate - 1) // rate
                chunks.extend(_resample(resampler, _resampling_pad(last_frame)))
            chunks.extend(_resample(resampler, None))
    except (OSError, av.FFmpegError, ValueError) as exc:
        raise ConversionError(f"Cannot decode audio {name!r}: {exc}") from exc

    if not chunks:
        raise ConversionError(f"No decodable audio samples in {name!r}")
    pcm = np.concatenate(chunks)[:trim_to]
    if not np.isfinite(pcm).all():  # e.g. finite doubles overflowing float32
        raise ConversionError(f"Non-finite audio samples in {name!r}")
    # Float sources and channel mixing can exceed the nominal PCM range.
    np.clip(pcm, -1, 1, out=pcm)
    return pcm


def _resample(resampler: av.AudioResampler, frame: av.AudioFrame | None) -> list[np.ndarray]:
    return [out.to_ndarray().ravel() for out in resampler.resample(frame) if out.samples]


def _resampling_pad(frame: av.AudioFrame) -> av.AudioFrame:
    # Provide at least 128 output samples' worth of input to start the default filter.
    ratio = (frame.sample_rate + _SAMPLE_RATE - 1) // _SAMPLE_RATE
    pad = av.AudioFrame(frame.format.name, frame.layout.name, samples=128 * ratio)
    pad.sample_rate = frame.sample_rate
    silence = b"\x80" if frame.format.name in {"u8", "u8p"} else b"\0"
    for plane in pad.planes:
        plane.update(silence * plane.buffer_size)
    return pad


class _FasterWhisper:
    def __init__(self, model_id: str, model: WhisperModel):
        self.model_id = model_id
        self._model: WhisperModel | None = model
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            model, self._model = self._model, None
            if model is not None:
                model.model.unload_model()

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        with self._lock:
            if self._model is None:
                raise ConversionError("faster-whisper CUDA model is closed")
            try:
                # Transcribe the full input without the optional ONNX-based VAD.
                segments, info = self._model.transcribe(
                    pcm, task="transcribe", language=None, vad_filter=False,
                )
                # Inference can fail while advancing the iterator, not just on the call.
                raw_segments = tuple((segment.start, segment.text) for segment in segments)
                language = info.language.lower()
            except Exception as exc:
                raise ConversionError(f"faster-whisper CUDA transcription failed: {exc}") from exc
        return Transcription(
            language=language,
            segments=tuple(Segment(start=start, text=text) for start, text in raw_segments),
        )


_CT2_STREAM_NAMES = ("model.bin", "config.json", "vocabulary.json", "vocabulary.txt")
_CT2_FILE_NAMES = frozenset((*_CT2_STREAM_NAMES, "tokenizer.json", "preprocessor_config.json"))


def _validate_device_index(device_index: int) -> None:
    if type(device_index) is not int or device_index < 0:
        raise ConversionError("CUDA device_index must be a non-negative integer")


def _faster_whisper_files(
    path: Path, selected: Mapping[str, Path] | None, stack: ExitStack,
) -> dict[str, bytes | BinaryIO]:
    if selected is not None:
        if not selected.keys() <= _CT2_FILE_NAMES:
            raise ConversionError("Unsupported faster-whisper file name")
        for name in ("tokenizer.json", "model.bin"):
            if name not in selected:
                raise ConversionError(f"Missing faster-whisper file {name}")

    def file_for(name: str) -> Path | None:
        return path / name if selected is None else selected.get(name)

    # local_files_only does not govern the fallback tokenizer fetch. Nonempty
    # tokenizer bytes and defaults for an absent preprocessor prevent fallback.
    tokenizer_path = file_for("tokenizer.json")
    assert tokenizer_path is not None
    tokenizer = tokenizer_path.read_bytes()
    if not tokenizer:
        raise ConversionError(f"Empty local faster-whisper tokenizer.json: {tokenizer_path}")
    result: dict[str, bytes | BinaryIO] = {"tokenizer.json": tokenizer}
    for name in _CT2_STREAM_NAMES:
        asset = file_for(name)
        if asset is None:
            continue
        try:
            result[name] = stack.enter_context(asset.open("rb"))
        except FileNotFoundError:
            if selected is not None or name == "model.bin":
                raise

    preprocessor = b"{}"
    asset = file_for("preprocessor_config.json")
    if asset is not None:
        try:
            preprocessor = asset.read_bytes() or preprocessor
        except FileNotFoundError:
            if selected is not None:
                raise
    result["preprocessor_config.json"] = preprocessor
    return result


def open_faster_whisper(
    model_path: str | os.PathLike[str],
    *,
    model_id: str,
    compute_type: str = "float16",
    device_index: int = 0,
    files: Mapping[str, Path] | None = None,
) -> ResidentSpeechModel:
    """Open a local CUDA model; with explicit files, model_path is only a label."""
    _validate_device_index(device_index)
    path = Path(model_path)
    if files is None and not path.is_dir():
        raise ConversionError(f"faster-whisper requires a local model directory: {path}")
    try:
        with ExitStack() as stack:
            model_files = _faster_whisper_files(path, None if files is None else dict(files), stack)
            # An eager ONNX import in a backend dependency must not initialize telemetry.
            disable_onnx_telemetry()
            _disable_cuda_disk_cache()
            from faster_whisper import WhisperModel

            model = WhisperModel(
                str(path), local_files_only=True, device="cuda", device_index=device_index,
                compute_type=compute_type, files=model_files,
            )
            native = model.model
            device, indices = native.device, native.device_index
            if device != "cuda" or indices != [device_index]:
                native.unload_model()
                raise RuntimeError(
                    f"Requested CUDA device {device_index}, but CTranslate2 reported "
                    f"device={device!r}, device_index={indices!r}"
                )
    except Exception as exc:
        raise ConversionError(f"Cannot load faster-whisper CUDA model {path}: {exc}") from exc
    return _FasterWhisper(model_id, model)


# whisper.cpp's log callback is process-wide, so serialize its use during init.
_CPP_INIT_LOCK = Lock()
# Each pattern must fullmatch one complete callback record; a newline is allowed
# only as the record terminator, so text embedded in a model path cannot match.
_CPP_CUDA_INIT = re.compile(r"whisper_backend_init_gpu: using CUDA([0-9]+) backend\n?")
_CPP_CUDA_FAILED = re.compile(
    r"whisper_backend_init(?:_gpu)?: (?:no GPU found|failed to initialize CUDA\d* backend)\n?"
)


class _PyWhisperCpp:
    def __init__(self, model_id: str, native: ModuleType, context: object, params: object):
        self.model_id = model_id
        self._native = native
        self._context: object | None = context
        self._params = params
        self._cleanup = weakref.finalize(self, native.whisper_free, context)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._context = None
            self._cleanup()  # finalizer runs at most once, including on collection

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        with self._lock:
            native, ctx = self._native, self._context
            if ctx is None:
                raise ConversionError("pywhispercpp CUDA model is closed")
            try:
                status = native.whisper_full(ctx, self._params, pcm, pcm.size)
                if status != 0:
                    raise RuntimeError(f"whisper_full returned {status}")
                language_id = native.whisper_full_lang_id(ctx)
                language = native.whisper_lang_str(language_id) if language_id >= 0 else None
                if not language:
                    raise RuntimeError("whisper.cpp did not report a detected language")
                raw_segments = tuple(
                    (
                        native.whisper_full_get_segment_t0(ctx, i) / 100,
                        native.whisper_full_get_segment_text(ctx, i).decode("utf-8", errors="replace"),
                    )
                    for i in range(native.whisper_full_n_segments(ctx))
                )
            except Exception as exc:
                raise ConversionError(f"pywhispercpp CUDA transcription failed: {exc}") from exc
        return Transcription(
            language=language.lower(),
            segments=tuple(Segment(start=start, text=text) for start, text in raw_segments),
        )


def _open_cpp_context(native: ModuleType, path: Path, device_index: int) -> object:
    params = native.whisper_context_default_params()
    params.use_gpu = True
    params.gpu_device = device_index
    diagnostics: list[str] = []

    def log(_level: int, message: str) -> None:
        diagnostics.append(message)

    with _CPP_INIT_LOCK:
        native.whisper_log_set(log)
        try:
            context = native.whisper_init_from_file_with_params(str(path), params)
        finally:
            native.whisper_log_set(None)

    if context is None:
        detail = "".join(diagnostics[-4:]).strip()
        raise RuntimeError(f"whisper.cpp could not initialize the model: {detail}")
    # use_gpu is only a request: whisper.cpp may silently initialize a CPU context.
    # Match complete callback records, never the combined log, so substrings of an
    # untrusted model path cannot pass for a CUDA initialization record.
    initialized = {
        int(match[1])
        for record in diagnostics
        if (match := _CPP_CUDA_INIT.fullmatch(record)) is not None
    }
    if initialized != {device_index} or any(
        _CPP_CUDA_FAILED.fullmatch(record) for record in diagnostics
    ):
        native.whisper_free(context)
        raise RuntimeError(f"whisper.cpp did not initialize CUDA device {device_index}")
    return context


def open_pywhispercpp(
    model_path: str | os.PathLike[str], *, model_id: str, device_index: int = 0,
) -> ResidentSpeechModel:
    """Open a local CUDA model, including a caller-held descriptor path."""
    _validate_device_index(device_index)
    # Do not resolve the path: native code must open the supplied descriptor link
    # while its owner still holds it, rather than reopening the original filename.
    path = Path(model_path)
    if not path.is_file():
        raise ConversionError(f"pywhispercpp requires an existing local model file: {path}")
    try:
        _disable_cuda_disk_cache()
        # Model.transcribe drops whisper_full's return code; use the binding directly
        # to detect failures and read the language from this same inference pass.
        import _pywhispercpp as native

        params = native.whisper_full_default_params(native.WHISPER_SAMPLING_GREEDY)
        # The installed setter accepts the empty string for auto, not the word "auto".
        params.language = ""
        params.detect_language = False  # True stops after language detection.
        params.translate = False
        params.print_progress = False
        params.print_realtime = False
        context = _open_cpp_context(native, path, device_index)
    except Exception as exc:
        raise ConversionError(f"Cannot load pywhispercpp CUDA model {path}: {exc}") from exc
    return _PyWhisperCpp(model_id, native, context, params)
