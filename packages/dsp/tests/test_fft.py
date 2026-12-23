"""Tests for the public FFT engine and window functions."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import ChannelLayout, FFTEngine, WindowFunction, create_window


def test_fft_then_ifft_restores_mono_signal() -> None:
    """The default rectangular window preserves a mono signal on inversion."""
    samples = np.array([0.0, 0.25, -0.5, 0.75, -1.0, 0.5], dtype=np.float32)

    spectrum = FFTEngine().fft(samples, sample_rate=48_000)
    restored = FFTEngine().ifft(spectrum)

    np.testing.assert_allclose(restored, samples, rtol=1e-6, atol=1e-6)
    assert restored.dtype == np.dtype(np.float32)
    assert restored.shape == samples.shape


def test_fft_then_ifft_restores_stereo_signal() -> None:
    """The rectangular window preserves both stereo channels on inversion."""
    samples = np.array(
        [[0.0, 0.5], [0.25, -0.5], [-0.75, 0.75], [1.0, -1.0]],
        dtype=np.float32,
    )

    spectrum = FFTEngine().fft(samples, sample_rate=44_100)
    restored = FFTEngine().ifft(spectrum)

    np.testing.assert_allclose(restored, samples, rtol=1e-6, atol=1e-6)
    assert restored.shape == samples.shape


def test_fft_spectrum_has_expected_bin_dimensions() -> None:
    """A real FFT has n // 2 + 1 bins for odd and even frame counts."""
    engine = FFTEngine()

    for frame_count in (8, 9):
        mono = np.zeros(frame_count, dtype=np.float32)
        stereo = np.zeros((frame_count, 2), dtype=np.float32)

        mono_spectrum = engine.fft(mono, sample_rate=48_000)
        stereo_spectrum = engine.fft(stereo, sample_rate=48_000)
        expected_bins = frame_count // 2 + 1

        assert mono_spectrum.frequency_bins.shape == (expected_bins,)
        assert mono_spectrum.coefficients.shape == (expected_bins, 1)
        assert mono_spectrum.magnitude.shape == (expected_bins, 1)
        assert mono_spectrum.phase.shape == (expected_bins, 1)
        assert stereo_spectrum.coefficients.shape == (expected_bins, 2)
        assert stereo_spectrum.magnitude.shape == (expected_bins, 2)
        assert stereo_spectrum.phase.shape == (expected_bins, 2)


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (WindowFunction.HANN, np.hanning(5)),
        (WindowFunction.HAMMING, np.hamming(5)),
        (WindowFunction.BLACKMAN, np.blackman(5)),
        (WindowFunction.RECTANGULAR, np.ones(5)),
    ],
)
def test_create_window_returns_expected_coefficients(
    function: WindowFunction,
    expected: NDArray[np.float64],
) -> None:
    """Every window selector produces its corresponding NumPy coefficients."""
    actual = create_window(5, function)

    assert actual.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(actual, expected.astype(np.float32), atol=1e-7)


def test_fft_handles_mono_and_stereo_layouts() -> None:
    """The spectral result records mono and stereo layout independently."""
    engine = FFTEngine()
    mono = np.ones(4, dtype=np.float32)
    stereo = np.ones((4, 2), dtype=np.float32)

    mono_spectrum = engine.fft(mono, sample_rate=48_000)
    stereo_spectrum = engine.fft(stereo, sample_rate=48_000)

    assert mono_spectrum.channel_layout is ChannelLayout.MONO
    assert stereo_spectrum.channel_layout is ChannelLayout.STEREO
    assert engine.ifft(mono_spectrum).shape == mono.shape
    assert engine.ifft(stereo_spectrum).shape == stereo.shape


def test_fft_preserves_two_dimensional_mono_shape() -> None:
    """A one-column mono input is restored with its original shape."""
    samples = np.ones((5, 1), dtype=np.float32)

    restored = FFTEngine().ifft(FFTEngine().fft(samples, sample_rate=48_000))

    assert restored.shape == samples.shape


def test_non_rectangular_window_is_inverted_as_windowed_audio() -> None:
    """IFFT returns the transformed, windowed signal for lossy windows."""
    samples = np.ones(5, dtype=np.float32)
    engine = FFTEngine()

    restored = engine.ifft(engine.fft(samples, 48_000, WindowFunction.HANN))

    np.testing.assert_allclose(
        restored,
        samples * np.hanning(5).astype(np.float32),
        atol=1e-6,
    )
