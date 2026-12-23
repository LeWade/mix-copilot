"""Tests for aggregate mono and stereo loudness metrics."""

import numpy as np
import pytest

from dsp import ChannelLayout, LoudnessAnalysis, LoudnessAnalyzer


def test_sine_wave_rms_matches_expected_value() -> None:
    """An integer-cycle sinusoid has RMS equal to amplitude / sqrt(2)."""
    frame_count = 64
    amplitude = 0.8
    frame_indices = np.arange(frame_count, dtype=np.float32)
    samples = (amplitude * np.sin(2 * np.pi * 8 * frame_indices / frame_count)).astype(
        np.float32
    )

    analysis = LoudnessAnalyzer().analyze(samples)

    assert analysis.rms == pytest.approx(amplitude / np.sqrt(2), rel=1e-6)


def test_peak_is_maximum_absolute_sample() -> None:
    """Peak uses the largest absolute value, including negative samples."""
    samples = np.array([0.25, -0.75, 0.5], dtype=np.float32)

    assert LoudnessAnalyzer().peak(samples) == pytest.approx(0.75)


def test_true_peak_is_currently_sample_peak() -> None:
    """True peak remains the documented sample-peak proxy until oversampling."""
    samples = np.array([0.1, -0.9, 0.2], dtype=np.float32)

    analysis = LoudnessAnalyzer().analyze(samples)

    assert analysis.true_peak == analysis.peak == pytest.approx(0.9)


def test_crest_factor_matches_sine_and_impulse_signals() -> None:
    """A sine has crest factor sqrt(2), while a four-frame impulse is two."""
    frame_indices = np.arange(64, dtype=np.float32)
    sine = np.sin(2 * np.pi * 8 * frame_indices / 64).astype(np.float32)
    impulse = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    analyzer = LoudnessAnalyzer()

    assert analyzer.crest_factor(sine) == pytest.approx(np.sqrt(2), rel=1e-6)
    assert analyzer.crest_factor(impulse) == pytest.approx(2.0)


def test_analysis_supports_mono_and_stereo() -> None:
    """Mono and stereo layouts are identified and metrics cover all channels."""
    mono = np.array([0.25, -0.25], dtype=np.float32)
    stereo = np.array([[0.25, -0.75], [-0.5, 0.5]], dtype=np.float32)
    analyzer = LoudnessAnalyzer()

    mono_result = analyzer.analyze(mono)
    stereo_result = analyzer.analyze(stereo)

    assert isinstance(mono_result, LoudnessAnalysis)
    assert mono_result.channel_layout is ChannelLayout.MONO
    assert stereo_result.channel_layout is ChannelLayout.STEREO
    assert stereo_result.peak == pytest.approx(0.75)
    assert stereo_result.rms == pytest.approx(np.sqrt(1.125 / 4))


def test_silence_returns_zero_without_dividing_by_zero() -> None:
    """A silent mono or stereo input returns zero crest factor and metrics."""
    analyzer = LoudnessAnalyzer()

    for samples in (
        np.zeros(8, dtype=np.float32),
        np.zeros((8, 2), dtype=np.float32),
    ):
        analysis = analyzer.analyze(samples)

        assert analysis.peak == 0.0
        assert analysis.true_peak == 0.0
        assert analysis.rms == 0.0
        assert analysis.crest_factor == 0.0


def test_rms_and_crest_factor_helpers_match_analysis() -> None:
    """Convenience methods return the corresponding analyzed scalar metrics."""
    samples = np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32)
    analyzer = LoudnessAnalyzer()
    analysis = analyzer.analyze(samples)

    assert analyzer.rms(samples) == analysis.rms
    assert analyzer.crest_factor(samples) == analysis.crest_factor
