"""Tests for Butterworth filter design and mono/stereo application."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import (
    FilterDesigner,
    FilterSpec,
    FilterType,
    InvalidFilterSpecError,
)


def _two_tone_signal(sample_count: int, sample_rate: int) -> NDArray[np.float32]:
    """Return equal-amplitude, bin-centred 200 Hz and 2000 Hz tones."""
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    return np.asarray(
        np.sin(2 * np.pi * 200 * time) + np.sin(2 * np.pi * 2_000 * time),
        dtype=np.float32,
    )


def _amplitude_at(
    samples: NDArray[np.float32], frequency: int, sample_rate: int
) -> float:
    """Measure the one-sided FFT amplitude at an integer-bin frequency."""
    bin_index = frequency * samples.size // sample_rate
    spectrum = np.fft.rfft(samples)
    return float(2 * abs(spectrum[bin_index]) / samples.size)


def test_lowpass_suppresses_high_frequencies() -> None:
    """A Butterworth low-pass retains 200 Hz and attenuates 2000 Hz."""
    sample_rate = 8_192
    samples = _two_tone_signal(8_192, sample_rate)
    spec = FilterSpec(FilterType.LOW_PASS, sample_rate, cutoff_hz=500.0, order=4)

    filtered = FilterDesigner().apply(samples, spec)

    assert _amplitude_at(filtered, 200, sample_rate) > 0.9
    assert _amplitude_at(filtered, 2_000, sample_rate) < 0.1


def test_highpass_suppresses_low_frequencies() -> None:
    """A Butterworth high-pass attenuates 200 Hz and retains 2000 Hz."""
    sample_rate = 8_192
    samples = _two_tone_signal(8_192, sample_rate)
    spec = FilterSpec(FilterType.HIGH_PASS, sample_rate, cutoff_hz=500.0, order=4)

    filtered = FilterDesigner().apply(samples, spec)

    assert _amplitude_at(filtered, 200, sample_rate) < 0.1
    assert _amplitude_at(filtered, 2_000, sample_rate) > 0.9


def test_bandpass_retains_only_the_requested_range() -> None:
    """A band-pass keeps a 1000 Hz tone while suppressing 100 and 2500 Hz."""
    sample_rate = 8_192
    sample_count = 8_192
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    samples = np.asarray(
        sum(np.sin(2 * np.pi * frequency * time) for frequency in (100, 1_000, 2_500)),
        dtype=np.float32,
    )
    spec = FilterSpec(
        FilterType.BAND_PASS,
        sample_rate,
        cutoff_hz=(500.0, 1_500.0),
        order=4,
    )

    filtered = FilterDesigner().apply(samples, spec)

    assert _amplitude_at(filtered, 100, sample_rate) < 0.1
    assert _amplitude_at(filtered, 1_000, sample_rate) > 0.9
    assert _amplitude_at(filtered, 2_500, sample_rate) < 0.1


def test_filter_supports_mono_and_stereo_and_preserves_shape() -> None:
    """Filtering keeps float32 dtype and processes channels independently."""
    sample_rate = 8_192
    sample_count = 8_192
    time = np.arange(sample_count, dtype=np.float32) / sample_rate
    mono = np.sin(2 * np.pi * 200 * time).astype(np.float32)
    stereo = np.column_stack(
        (
            np.sin(2 * np.pi * 200 * time),
            np.sin(2 * np.pi * 2_000 * time),
        )
    ).astype(np.float32)
    designer = FilterDesigner()
    spec = FilterSpec(FilterType.LOW_PASS, sample_rate, cutoff_hz=500.0)

    filtered_mono = designer.apply(mono, spec)
    filtered_stereo = designer.apply(stereo, spec)

    assert filtered_mono.shape == mono.shape
    assert filtered_stereo.shape == stereo.shape
    assert filtered_mono.dtype == np.dtype(np.float32)
    assert filtered_stereo.dtype == np.dtype(np.float32)
    assert _amplitude_at(filtered_stereo[:, 0], 200, sample_rate) > 0.9
    assert _amplitude_at(filtered_stereo[:, 1], 2_000, sample_rate) < 0.1


def test_invalid_cutoff_raises_typed_exception() -> None:
    """Cutoffs at or above Nyquist are rejected by the filter spec."""
    with pytest.raises(InvalidFilterSpecError):
        FilterSpec(FilterType.LOW_PASS, 8_000, cutoff_hz=4_000.0)


def test_invalid_bandpass_ordering_raises_typed_exception() -> None:
    """Band-pass lower and upper cutoffs must be strictly ordered."""
    with pytest.raises(InvalidFilterSpecError):
        FilterSpec(FilterType.BAND_PASS, 8_000, cutoff_hz=(1_000.0, 500.0))


def test_invalid_filter_order_raises_typed_exception() -> None:
    """Butterworth order must be a positive integer."""
    with pytest.raises(InvalidFilterSpecError):
        FilterSpec(FilterType.HIGH_PASS, 8_000, cutoff_hz=500.0, order=0)
