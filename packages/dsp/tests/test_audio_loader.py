"""Tests for loading supported WAV audio and reporting invalid inputs."""

from pathlib import Path

import numpy as np
import pytest

import soundfile as sf
from dsp import (
    AudioLoader,
    AudioLoaderError,
    EmptyAudioError,
    FileNotFoundAudioError,
    UnsupportedFormatError,
)

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("filename", "channels", "bit_depth"),
    [
        ("mono_pcm16.wav", 1, 16),
        ("stereo_pcm24.wav", 2, 24),
        ("mono_float32.wav", 1, 32),
    ],
)
def test_loads_supported_wav_files(
    filename: str,
    channels: int,
    bit_depth: int,
) -> None:
    """Decoded samples and metadata retain source channels and precision."""
    audio = AudioLoader().load(FIXTURE_DIRECTORY / filename)

    assert audio.samples.dtype == np.dtype(np.float32)
    assert audio.samples.shape == (3, channels)
    assert audio.metadata.sample_rate == 48_000
    assert audio.metadata.channels == channels
    assert audio.metadata.duration_seconds == pytest.approx(3 / 48_000)
    assert audio.metadata.bit_depth == bit_depth


def test_raises_for_missing_file(tmp_path: Path) -> None:
    """A missing path raises the dedicated not-found exception."""
    with pytest.raises(FileNotFoundAudioError):
        AudioLoader().load(tmp_path / "missing.wav")


def test_raises_for_zero_byte_file(tmp_path: Path) -> None:
    """A zero-byte file is rejected as empty before decoding."""
    empty_path = tmp_path / "empty.wav"
    empty_path.touch()

    with pytest.raises(EmptyAudioError):
        AudioLoader().load(empty_path)


def test_raises_for_unsupported_container(tmp_path: Path) -> None:
    """A non-WAV audio file raises the dedicated format exception."""
    unsupported_path = tmp_path / "unsupported.flac"
    sf.write(
        unsupported_path,
        np.array([0.0, 0.25, -0.25], dtype=np.float32),
        48_000,
        format="FLAC",
    )

    with pytest.raises(UnsupportedFormatError):
        AudioLoader().load(unsupported_path)


def test_raises_for_wav_without_audio_frames(tmp_path: Path) -> None:
    """A valid WAV header with no frames raises the empty-audio exception."""
    empty_path = tmp_path / "no_frames.wav"
    sf.write(empty_path, np.empty((0, 1), dtype=np.float32), 48_000, format="WAV")

    with pytest.raises(EmptyAudioError):
        AudioLoader().load(empty_path)


def test_loader_error_is_the_base_exception() -> None:
    """All dedicated loading errors inherit the public base exception."""
    assert issubclass(UnsupportedFormatError, AudioLoaderError)
    assert issubclass(EmptyAudioError, AudioLoaderError)
    assert issubclass(FileNotFoundAudioError, AudioLoaderError)
