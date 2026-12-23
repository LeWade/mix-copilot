"""Tests for typed magnitude, phase, and frequency-axis analysis."""

import numpy as np
import pytest

from dsp import ChannelLayout, SpectrumAnalysis, SpectrumAnalyzer


@pytest.mark.parametrize("fft_size", [1, 2, 7, 8, 15, 16, 63, 64])
def test_analyze_returns_correct_number_of_frequency_bins(fft_size: int) -> None:
    """The analyzer supports arbitrary positive sizes for real FFTs."""
    samples = np.zeros(fft_size, dtype=np.float32)

    analysis = SpectrumAnalyzer().analyze(samples, sample_rate=48_000)

    assert isinstance(analysis, SpectrumAnalysis)
    assert analysis.fft_size == fft_size
    assert analysis.frequency_bins.shape == (fft_size // 2 + 1,)
    assert analysis.magnitude.shape == (fft_size // 2 + 1, 1)
    assert analysis.phase.shape == (fft_size // 2 + 1, 1)


def test_sine_peak_is_reported_at_the_matching_frequency() -> None:
    """A bin-centred sinusoid peaks at its frequency coordinate."""
    fft_size = 64
    sample_rate = 1_024
    sine_frequency = 128
    frame_indices = np.arange(fft_size, dtype=np.float32)
    samples = np.sin(2 * np.pi * sine_frequency * frame_indices / sample_rate)

    analysis = SpectrumAnalyzer().analyze(samples.astype(np.float32), sample_rate)
    peak_bin = int(np.argmax(analysis.magnitude[:, 0]))

    assert analysis.frequency_bins[peak_bin] == pytest.approx(sine_frequency)


def test_phase_size_matches_frequency_bins() -> None:
    """Phase has one spectral value per frequency bin and channel."""
    samples = np.ones((31, 2), dtype=np.float32)

    analysis = SpectrumAnalyzer().analyze(samples, sample_rate=44_100)

    assert analysis.phase.shape == (31 // 2 + 1, 2)
    assert analysis.phase.dtype == np.dtype(np.float32)


def test_stereo_channels_are_analyzed_independently() -> None:
    """Different tones in left and right channels retain distinct peaks."""
    fft_size = 64
    sample_rate = 1_024
    frame_indices = np.arange(fft_size, dtype=np.float32)
    left = np.sin(2 * np.pi * 128 * frame_indices / sample_rate)
    right = np.sin(2 * np.pi * 256 * frame_indices / sample_rate)
    stereo = np.column_stack((left, right)).astype(np.float32)

    analysis = SpectrumAnalyzer().analyze(stereo, sample_rate)

    assert analysis.channel_layout is ChannelLayout.STEREO
    assert np.argmax(analysis.magnitude, axis=0).tolist() == [8, 16]
    assert analysis.frequency_bins[8] == pytest.approx(128)
    assert analysis.frequency_bins[16] == pytest.approx(256)


def test_magnitude_and_phase_helpers_return_typed_arrays() -> None:
    """Convenience API methods expose the respective spectrum arrays."""
    samples = np.arange(16, dtype=np.float32)
    analyzer = SpectrumAnalyzer()

    magnitude = analyzer.analyze_magnitude(samples, sample_rate=48_000)
    phase = analyzer.analyze_phase(samples, sample_rate=48_000)

    assert magnitude.shape == (16 // 2 + 1, 1)
    assert phase.shape == magnitude.shape
    assert magnitude.dtype == np.dtype(np.float32)
    assert phase.dtype == np.dtype(np.float32)
