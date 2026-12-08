"""Black-box audio converter tests; all audio and speech results are synthetic."""

import struct
import tempfile
import wave
from collections.abc import Callable, Iterator
from pathlib import Path

import av
import numpy as np
from pydantic import ValidationError
import pytest

from archivist.convert.audio import AudioText, Segment, Transcription, convert_audio
from archivist.errors import ConversionError


@pytest.fixture
def audio_dir() -> Iterator[Path]:
    scratch = Path(__file__).resolve().parents[2] / "tests" / "tmp"
    # TMPDIR is set to this directory for suite runs; also keep standalone runs local.
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hidden-audio-", dir=scratch) as directory:
        yield Path(directory)


def write_wav(path: Path, *, rate: int, channels: int, samples: list[int]) -> Path:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return path


class FakeSpeech:
    model_id = "injected-local-speech/v1"

    def __init__(self, result: Transcription):
        self.result = result
        self.calls: list[np.ndarray] = []

    def transcribe(self, pcm: np.ndarray) -> Transcription:
        self.calls.append(pcm)
        return self.result


def equal(inputs: object, expected: object, actual: object) -> None:
    assert actual == expected, f"input={inputs!r}; expected={expected!r}; actual={actual!r}"


def check_pcm(source: str, model: FakeSpeech, expected_samples: int) -> np.ndarray:
    equal((source, "speech calls"), 1, len(model.calls))
    pcm = model.calls[0]
    equal((source, "PCM type"), True, isinstance(pcm, np.ndarray))
    equal(
        (source, "PCM layout"),
        ((expected_samples,), np.dtype("float32"), True),
        (pcm.shape, pcm.dtype, pcm.flags.c_contiguous),
    )
    bounds = (float(pcm.min()), float(pcm.max()))
    assert -1 <= bounds[0] <= bounds[1] <= 1, (
        f"input={source!r}; expected=finite normalized PCM within [-1, 1]; actual={bounds!r}"
    )
    return pcm


def close_pcm(inputs: object, expected: np.ndarray, actual: np.ndarray, *, tol: float) -> None:
    errors = np.abs(actual - expected)
    worst = int(np.argmax(errors))
    assert np.all(errors <= tol), (
        f"input={inputs!r}, sample={worst}; expected={expected[worst]!r} ± {tol!r}; "
        f"actual={actual[worst]!r}"
    )


def expect_exception(
    inputs: object, kind: type[Exception], operation: Callable[[], object]
) -> Exception:
    try:
        result = operation()
    except Exception as error:
        assert isinstance(error, kind), (
            f"input={inputs!r}; expected={kind.__name__}; actual={error!r}"
        )
        return error
    pytest.fail(f"input={inputs!r}; expected={kind.__name__}; actual=returned {result!r}")


def test_native_pcm_is_contiguous_float32_and_normalized(audio_dir: Path) -> None:
    samples = [-32768, -16384, -256, 0, 256, 16384, 32767] * 61
    path = write_wav(audio_dir / "16k mono.wav", rate=16000, channels=1, samples=samples)
    model = FakeSpeech(Transcription(language="es", segments=()))

    convert_audio(str(path), model)

    source = f"{path.name}, signed 16-bit mono with signed extrema and silence"
    pcm = check_pcm(source, model, len(samples))
    close_pcm(source, np.asarray(samples) / 32768, pcm, tol=1 / 32768)


def test_stereo_downmix_resamples_full_duration_and_tail(audio_dir: Path) -> None:
    # Each 50 ms region exercises a different mix, with transitions far from probes.
    regions = [(0, 0), (24000, -24000), (-16384, -16384), (8192, 8192)]
    samples = [sample for stereo in regions for sample in list(stereo) * 2400]
    path = write_wav(audio_dir / "48k stereo.wav", rate=48000, channels=2, samples=samples)
    model = FakeSpeech(Transcription(language="es", segments=()))

    convert_audio(path, model)

    source = f"{path.name}, 4 × 50 ms at 48000 Hz, stereo levels {regions}"
    pcm = check_pcm(source, model, 3200)
    # Stereo-to-mono gain is not specified. Check cancellation and use the
    # reference plateau to check linearity, polarity and the end of the tail.
    reference = float(pcm[2000])
    assert reference < -0.015, (
        f"input={source!r}, sample=2000; expected=non-silent negative plateau; "
        f"actual={reference!r}"
    )
    for portion, level in [
        (slice(200, 600), 0.0),
        (slice(1000, 1400), 0.0),
        (slice(1800, 2200), reference),
        (slice(3100, 3200), -reference / 2),
    ]:
        window = pcm[portion]
        close_pcm((source, portion), np.full(window.shape, level), window, tol=0.015)


def test_multistream_container_uses_only_first_audio_stream(audio_dir: Path) -> None:
    path = audio_dir / "two tracks.mka"
    tracks = (8192, -16384)
    count = 1600
    with av.open(str(path), mode="w", format="matroska") as output:
        streams = [output.add_stream("pcm_s16le", rate=16000, layout="mono") for _ in tracks]
        for stream, level in zip(streams, tracks, strict=True):
            samples = np.full((1, count), level, dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            frame.sample_rate = 16000
            for packet in stream.encode(frame):
                output.mux(packet)
        for stream in streams:
            for packet in stream.encode(None):
                output.mux(packet)
    model = FakeSpeech(Transcription(language="fr", segments=()))

    convert_audio(path, model)

    source = f"{path.name}, two 16 kHz mono tracks at levels {tracks}"
    pcm = check_pcm(source, model, count)
    close_pcm(source, np.full(count, 0.25), pcm, tol=1 / 32768)


def test_timestamped_lines_are_stable_spoken_language_source_quotes(audio_dir: Path) -> None:
    path = write_wav(audio_dir / "séance.wav", rate=16000, channels=1, samples=[1234] * 1600)
    entries = (
        (3600.0, "  À\tmidi.\n"),
        (2.91, "Plus tard."),
        (3599.999, "  Voilà\n\r\tle\u00a0pont.  "),
        (2.125, " Première   arrivée. "),
        (1.9, "\t\u2003\n"),
        (2.125, "Deuxième arrivée."),
        (0.999, " Départ. "),
        (360000.5, "Fin."),
    )
    model = FakeSpeech(
        Transcription(language="fr", segments=tuple(Segment(start=t, text=s) for t, s in entries))
    )
    before = path.read_bytes()

    result = convert_audio(path, model)

    expected_body = (
        "[00:00:00] Départ.\n"
        "[00:00:02] Première arrivée.\n"
        "[00:00:02] Deuxième arrivée.\n"
        "[00:00:02] Plus tard.\n"
        "[00:59:59] Voilà le pont.\n"
        "[01:00:00] À midi.\n"
        "[100:00:00] Fin.\n"
    )
    source = (path.name, entries)
    equal((source, "result type"), True, isinstance(result, AudioText))
    equal((source, "citation timestamps and verbatim spoken text"), expected_body, result.body)
    equal(
        (source, "writer metadata"),
        ("fr", model.model_id, ()),
        (result.language, result.model, result.pages_without_text),
    )
    equal(
        (path.name, "converter does not write companions"),
        [path.name],
        sorted(p.name for p in audio_dir.iterdir()),
    )
    equal((path.name, "source bytes unchanged"), before, path.read_bytes())


@pytest.mark.parametrize("entries", [(), ((0.0, " \t\n\u2003"),)], ids=["no-segments", "blank-only"])
def test_valid_silence_has_empty_body_and_keeps_detected_language(
    audio_dir: Path, entries: tuple[tuple[float, str], ...]
) -> None:
    path = write_wav(audio_dir / "silence.wav", rate=16000, channels=1, samples=[0] * 160)
    model = FakeSpeech(
        Transcription(language="ja", segments=tuple(Segment(start=t, text=s) for t, s in entries))
    )

    result = convert_audio(path, model)

    pcm = check_pcm(path.name, model, 160)
    close_pcm(path.name, np.zeros(160), pcm, tol=0)
    equal(
        (path.name, entries),
        ("", "ja", model.model_id, ()),
        (result.body, result.language, result.model, result.pages_without_text),
    )


@pytest.mark.parametrize("case", ["missing", "corrupt", "empty-stream", "no-audio-stream"])
def test_audio_errors_identify_source_without_calling_speech(audio_dir: Path, case: str) -> None:
    path = audio_dir / f"{case} source.wav"
    if case == "corrupt":
        path.write_bytes(b"This is not a WAV or any other media file.\x00\x81")
    elif case == "empty-stream":
        write_wav(path, rate=16000, channels=1, samples=[])
    elif case == "no-audio-stream":
        path = path.with_suffix(".ppm")
        path.write_bytes(b"P6\n2 2\n255\n" + bytes(12))
    model = FakeSpeech(Transcription(language="en", segments=()))

    error = expect_exception(path, ConversionError, lambda: convert_audio(path, model))

    detail = str(error)
    assert path.name in detail, (
        f"input={str(path)!r}; expected=error naming {path.name!r}; actual={detail!r}"
    )
    equal((path, "speech calls for bad audio"), 0, len(model.calls))


@pytest.mark.parametrize("start", [-0.1, float("inf"), float("nan"), "1.0"])
def test_segment_rejects_invalid_timestamps(start: object) -> None:
    fields = {"start": start, "text": "word"}
    expect_exception(fields, ValidationError, lambda: Segment.model_validate(fields))


@pytest.mark.parametrize(
    "fields",
    [
        {"language": "", "segments": ()},
        {"language": "en", "segments": []},
        {"segments": ()},
        {"language": "en", "segments": (), "unexpected": True},
    ],
)
def test_transcription_rejects_invalid_fields(fields: dict[str, object]) -> None:
    expect_exception(fields, ValidationError, lambda: Transcription.model_validate(fields))
