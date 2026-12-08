"""Decode audio in-process and produce timestamped, untranslated companion text."""

from __future__ import annotations

import os
import re
import weakref
from contextlib import ExitStack
from dataclasses import dataclass
from math import floor
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, BinaryIO, Protocol

import av
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from archivist.convert import ConvertedText
from archivist.errors import ConversionError

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_Language = Annotated[str, StringConstraints(pattern=r"^[a-z]+(?:-[a-z0-9]+)*$")]
_SAMPLE_RATE = 16_000
_FLOAT_FORMATS = frozenset({"flt", "fltp", "dbl", "dblp"})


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


@dataclass
class _FasterWhisper:
    model_id: str
    _model: WhisperModel

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        try:
            segments, info = self._model.transcribe(pcm, task="transcribe", language=None)
            # Inference can fail while advancing the iterator, not just on the call.
            raw_segments = tuple((segment.start, segment.text) for segment in segments)
            language = info.language.lower()
        except Exception as exc:
            raise ConversionError(f"faster-whisper CUDA transcription failed: {exc}") from exc
        return Transcription(
            language=language,
            segments=tuple(Segment(start=start, text=text) for start, text in raw_segments),
        )


def open_faster_whisper(
    model_path: str | os.PathLike[str], *, model_id: str, compute_type: str = "float16"
) -> SpeechModel:
    """Open a complete local CTranslate2 model on CUDA."""
    path = Path(model_path)
    if not path.is_dir():
        raise ConversionError(f"faster-whisper requires a local model directory: {path}")
    # local_files_only does not govern the fallback tokenizer fetch. Supply
    # nonempty local tokenizer bytes through the documented files API instead.
    try:
        tokenizer = (path / "tokenizer.json").read_bytes()
    except OSError as exc:
        raise ConversionError(f"Cannot read local faster-whisper tokenizer.json in {path}") from exc
    if not tokenizer:
        raise ConversionError(f"Empty local faster-whisper tokenizer.json in {path}")
    try:
        from faster_whisper import WhisperModel

        with ExitStack() as stack:
            files: dict[str, bytes | BinaryIO] = {"tokenizer.json": tokenizer}
            files["model.bin"] = stack.enter_context((path / "model.bin").open("rb"))
            for name in ("config.json", "vocabulary.json", "vocabulary.txt"):
                try:
                    files[name] = stack.enter_context((path / name).open("rb"))
                except FileNotFoundError:
                    pass  # CTranslate2 validates the assets required for this model.
            try:
                files["preprocessor_config.json"] = (path / "preprocessor_config.json").read_bytes()
            except FileNotFoundError:
                pass
            model = WhisperModel(
                str(path), local_files_only=True, device="cuda", compute_type=compute_type,
                files=files,
            )
    except Exception as exc:
        raise ConversionError(f"Cannot load faster-whisper CUDA model {path}: {exc}") from exc
    return _FasterWhisper(model_id, model)


# whisper.cpp's log callback is process-wide, so serialize its use during init.
_CPP_INIT_LOCK = Lock()
# Each pattern must fullmatch one complete callback record; a newline is allowed
# only as the record terminator, so text embedded in a model path cannot match.
_CPP_CUDA_INIT = re.compile(r"whisper_backend_init_gpu: using CUDA\d* backend\n?")
_CPP_CUDA_FAILED = re.compile(
    r"whisper_backend_init(?:_gpu)?: (?:no GPU found|failed to initialize CUDA\d* backend)\n?"
)


class _PyWhisperCpp:
    def __init__(self, model_id: str, native: ModuleType, context: object, params: object):
        self.model_id = model_id
        self._native = native
        self._context = context
        self._params = params
        self._cleanup = weakref.finalize(self, native.whisper_free, context)

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        native, ctx = self._native, self._context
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


def _open_cpp_context(native: ModuleType, path: Path) -> object:
    params = native.whisper_context_default_params()
    params.use_gpu = True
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
    if not any(_CPP_CUDA_INIT.fullmatch(record) for record in diagnostics) or any(
        _CPP_CUDA_FAILED.fullmatch(record) for record in diagnostics
    ):
        native.whisper_free(context)
        raise RuntimeError("whisper.cpp did not initialize CUDA; a working CUDA build is required")
    return context


def open_pywhispercpp(model_path: str | os.PathLike[str], *, model_id: str) -> SpeechModel:
    """Open an existing local whisper.cpp model on a CUDA build of pywhispercpp."""
    path = Path(model_path)
    if not path.is_file():
        raise ConversionError(f"pywhispercpp requires an existing local model file: {path}")
    try:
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
        context = _open_cpp_context(native, path)
    except Exception as exc:
        raise ConversionError(f"Cannot load pywhispercpp CUDA model {path}: {exc}") from exc
    return _PyWhisperCpp(model_id, native, context, params)
