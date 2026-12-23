"""Tests for offline and streaming FFT spectrum analysis."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp.spectrum import (
    AveragingMode,
    SpectrumAnalyzer,
    SpectrumFrame,
    SpectrumSettings,
    WindowType,
)


def _settings(
    *,
    fft_size: int = 256,
    hop_size: int = 128,
    averaging: AveragingMode = AveragingMode.NONE,
    smoothing_factor: float = 0.5,
    window_type: WindowType = WindowType.HANN,
) -> SpectrumSettings:
    return SpectrumSettings(
        fft_size=fft_size,
        hop_size=hop_size,
        sample_rate=48_000,
        window_type=window_type,
        averaging=averaging,
        smoothing_factor=smoothing_factor,
    )


def _tone(
    frequency: float,
    amplitude: float = 0.75,
    frame_count: int = 256,
    dtype: type[np.float32] | type[np.float64] = np.float32,
) -> NDArray[np.float32] | NDArray[np.float64]:
    time = np.arange(frame_count, dtype=np.float64) / 48_000
    return np.asarray(amplitude * np.sin(2.0 * np.pi * frequency * time), dtype=dtype)


def test_sine_peak_reports_correct_frequency_and_amplitude() -> None:
    analyzer = SpectrumAnalyzer(_settings(window_type=WindowType.RECTANGULAR))

    frame = analyzer.analyze(_tone(3_000.0))

    assert isinstance(frame, SpectrumFrame)
    assert frame.peak_bins.tolist() == [16]
    assert frame.frequencies[frame.peak_bins[0]] == pytest.approx(3_000.0)
    assert frame.magnitude_linear[frame.peak_bins[0], 0] == pytest.approx(
        0.75, abs=1e-6
    )
    assert frame.magnitude_db[frame.peak_bins[0], 0] == pytest.approx(
        20.0 * np.log10(0.75), abs=1e-5
    )


def test_white_noise_produces_finite_spectrum() -> None:
    samples = np.random.default_rng(42).normal(size=256).astype(np.float32)
    frame = SpectrumAnalyzer(_settings()).analyze(samples)

    assert frame.magnitude_linear.shape == (129, 1)
    assert np.all(np.isfinite(frame.magnitude_linear))
    assert np.all(np.isfinite(frame.magnitude_db))
    assert float(np.mean(frame.magnitude_linear)) > 0.0


def test_streaming_overlap_uses_configured_hop_size() -> None:
    analyzer = SpectrumAnalyzer(_settings(fft_size=256, hop_size=64))
    samples = np.random.default_rng(5).normal(size=512).astype(np.float32)

    frames = analyzer.process(samples)

    assert len(frames) == 5
    reference_analyzer = SpectrumAnalyzer(_settings(hop_size=64))
    for frame_index, frame in enumerate(frames):
        start = frame_index * 64
        expected = reference_analyzer.analyze(samples[start : start + 256])
        np.testing.assert_array_equal(frame.magnitude_linear, expected.magnitude_linear)


def test_streaming_blocks_preserve_continuity_across_arbitrary_boundaries() -> None:
    samples = np.random.default_rng(19).normal(size=1_033).astype(np.float64)
    settings = _settings(fft_size=256, hop_size=80)
    complete_analyzer = SpectrumAnalyzer(settings)
    expected = complete_analyzer.process(samples)
    streaming_analyzer = SpectrumAnalyzer(settings)
    streamed = (
        streaming_analyzer.process(samples[:33])
        + streaming_analyzer.process(samples[33:600])
        + streaming_analyzer.process(samples[600:])
    )

    assert len(streamed) == len(expected)
    for actual, reference in zip(streamed, expected, strict=True):
        np.testing.assert_array_equal(
            actual.magnitude_linear, reference.magnitude_linear
        )
        np.testing.assert_array_equal(actual.phase, reference.phase)


def test_exponential_averaging_smooths_linear_magnitude() -> None:
    analyzer = SpectrumAnalyzer(
        _settings(averaging=AveragingMode.EXPONENTIAL, smoothing_factor=0.25)
    )
    first = analyzer.analyze(_tone(3_000.0, amplitude=0.2))
    second = analyzer.analyze(_tone(3_000.0, amplitude=1.0))

    assert first.magnitude_linear[16, 0] == pytest.approx(0.2, abs=1e-6)
    assert second.magnitude_linear[16, 0] == pytest.approx(0.4, abs=5e-6)


@pytest.mark.parametrize("window_type", list(WindowType))
def test_each_window_preserves_bin_centered_sine_amplitude(
    window_type: WindowType,
) -> None:
    frame = SpectrumAnalyzer(_settings(window_type=window_type)).analyze(_tone(3_000.0))

    assert frame.peak_bins[0] == 16
    assert frame.magnitude_linear[16, 0] == pytest.approx(0.75, abs=0.02)


def test_stereo_channels_match_independent_mono_analyses() -> None:
    left = _tone(3_000.0, amplitude=0.5)
    right = _tone(6_000.0, amplitude=0.25)
    stereo = np.column_stack((left, right)).astype(np.float32)
    analyzer = SpectrumAnalyzer(_settings(window_type=WindowType.RECTANGULAR))
    stereo_frame = analyzer.analyze(stereo)
    left_frame = analyzer.analyze(left)
    right_frame = analyzer.analyze(right)

    np.testing.assert_array_equal(
        stereo_frame.magnitude_linear[:, 0], left_frame.magnitude_linear[:, 0]
    )
    np.testing.assert_array_equal(
        stereo_frame.magnitude_linear[:, 1], right_frame.magnitude_linear[:, 0]
    )
    assert stereo_frame.peak_bins.tolist() == [16, 32]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_dtype_is_preserved_in_all_spectral_arrays(dtype: type) -> None:
    frame = SpectrumAnalyzer(_settings()).analyze(_tone(3_000.0, dtype=dtype))

    assert frame.frequencies.dtype == np.dtype(dtype)
    assert frame.magnitude_linear.dtype == np.dtype(dtype)
    assert frame.magnitude_db.dtype == np.dtype(dtype)
    assert frame.phase.dtype == np.dtype(dtype)
    assert frame.peak_bins.dtype == np.dtype(np.int64)


def test_reset_clears_overlap_and_exponential_average_state() -> None:
    analyzer = SpectrumAnalyzer(
        _settings(averaging=AveragingMode.EXPONENTIAL, smoothing_factor=0.25)
    )
    partial = analyzer.process(_tone(3_000.0, amplitude=0.2, frame_count=128))
    assert partial == ()
    analyzer.process(_tone(3_000.0, amplitude=0.2, frame_count=128))
    analyzer.reset()

    after_reset = analyzer.process(_tone(3_000.0, amplitude=1.0, frame_count=256))

    assert len(after_reset) == 1
    assert after_reset[0].magnitude_linear[16, 0] == pytest.approx(1.0, abs=5e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fft_size": 128},
        {"fft_size": 300},
        {"fft_size": 131_072},
        {"hop_size": 0},
        {"hop_size": 257},
        {"sample_rate": 0},
        {"smoothing_factor": -0.1},
        {"smoothing_factor": 1.1},
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict[str, int | float]) -> None:
    values: dict[str, int | float | WindowType | AveragingMode] = {
        "fft_size": 256,
        "hop_size": 128,
        "sample_rate": 48_000,
        "window_type": WindowType.HANN,
        "averaging": AveragingMode.NONE,
        "smoothing_factor": 0.5,
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        SpectrumSettings(**values)  # type: ignore[arg-type]


def test_input_validation_and_stream_dtype_consistency() -> None:
    analyzer = SpectrumAnalyzer(_settings())
    with pytest.raises(ValueError, match="length must equal"):
        analyzer.analyze(np.zeros(128, dtype=np.float32))
    with pytest.raises(TypeError, match="float32 or float64"):
        analyzer.analyze(np.zeros(256, dtype=np.int16))  # type: ignore[arg-type]
    analyzer.process(np.zeros(128, dtype=np.float32))
    with pytest.raises(TypeError, match="sample dtype changed"):
        analyzer.process(np.zeros(128, dtype=np.float64))
