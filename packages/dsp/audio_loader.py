"""Load supported WAV files into normalized, float32 sample arrays.

The loader uses SoundFile/libsndfile for WAV decoding. Returned samples always
have shape ``(frames, channels)`` and contain float32 values, regardless of
the source sample encoding. Metadata preserves the source sample rate, channel
count, duration, and sample bit depth. Only WAV containers with PCM 8/16/24/32
or IEEE float 32/64 subtypes are accepted.

This module does not resample, downmix, normalize, or otherwise process audio.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import soundfile as sf

from .types import AudioSamples

_SUPPORTED_SUBTYPE_BIT_DEPTHS: dict[str, int] = {
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


class AudioLoaderError(Exception):
    """Base exception for audio loading and validation failures."""


class UnsupportedFormatError(AudioLoaderError):
    """Raised when a file is not a supported WAV container or subtype."""


class EmptyAudioError(AudioLoaderError):
    """Raised when a file contains no audio frames or has zero bytes."""


class FileNotFoundAudioError(AudioLoaderError):
    """Raised when the requested audio path does not exist."""


@dataclass(frozen=True, slots=True)
class Metadata:
    """Source properties of the decoded audio.

    Attributes:
        sample_rate: Number of source frames per second.
        channels: Number of interleaved audio channels.
        duration_seconds: Duration calculated from source frames and rate.
        bit_depth: Source encoding precision in bits per sample.
    """

    sample_rate: int
    channels: int
    duration_seconds: float
    bit_depth: int


@dataclass(frozen=True, slots=True)
class AudioFile:
    """Decoded WAV samples and their source metadata.

    ``samples`` is always a two-dimensional float32 array with shape
    ``(frames, channels)``. Mono files retain a one-column channel dimension.
    """

    samples: AudioSamples
    metadata: Metadata


class AudioLoader:
    """Read supported WAV audio files as float32 arrays."""

    def load(self, path: Path) -> AudioFile:
        """Load a WAV file from ``path`` and return samples with metadata.

        Args:
            path: Path to an existing, non-empty WAV file.

        Returns:
            Decoded float32 samples in ``(frames, channels)`` order and source
            metadata.

        Raises:
            FileNotFoundAudioError: The path does not exist.
            EmptyAudioError: The path is zero bytes or contains no audio frames.
            UnsupportedFormatError: The container or subtype is unsupported.
            AudioLoaderError: The path is not a regular file or decoding fails.
        """
        if not path.exists():
            raise FileNotFoundAudioError(f"Audio file does not exist: {path}")
        if not path.is_file():
            raise AudioLoaderError(f"Audio path is not a regular file: {path}")
        if path.stat().st_size == 0:
            raise EmptyAudioError(f"Audio file is empty: {path}")

        try:
            info = sf.info(path)
        except (RuntimeError, ValueError, OSError) as exc:
            raise UnsupportedFormatError(
                f"Unable to read a supported WAV file: {path}"
            ) from exc

        if info.format != "WAV":
            raise UnsupportedFormatError(
                f"Unsupported audio container {info.format!r}; expected WAV"
            )
        if info.frames <= 0:
            raise EmptyAudioError(f"Audio file contains no frames: {path}")

        bit_depth = _SUPPORTED_SUBTYPE_BIT_DEPTHS.get(info.subtype)
        if bit_depth is None:
            raise UnsupportedFormatError(
                f"Unsupported WAV subtype {info.subtype!r} in {path}"
            )
        if info.samplerate <= 0 or info.channels <= 0:
            raise AudioLoaderError(f"Invalid WAV metadata in {path}")

        try:
            samples, sample_rate = sf.read(
                path,
                dtype="float32",
                always_2d=True,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            raise AudioLoaderError(f"Failed to decode WAV file: {path}") from exc

        audio_samples = np.asarray(samples, dtype=np.float32)
        if audio_samples.shape[0] == 0:
            raise EmptyAudioError(f"Audio file contains no frames: {path}")

        metadata = Metadata(
            sample_rate=sample_rate,
            channels=info.channels,
            duration_seconds=info.frames / info.samplerate,
            bit_depth=bit_depth,
        )
        return AudioFile(samples=audio_samples, metadata=metadata)


__all__ = [
    "AudioFile",
    "AudioLoader",
    "AudioLoaderError",
    "EmptyAudioError",
    "FileNotFoundAudioError",
    "Metadata",
    "UnsupportedFormatError",
]
