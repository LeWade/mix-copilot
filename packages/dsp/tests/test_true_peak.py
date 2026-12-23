"""Tests for the BS.1770 oversampled true-peak meter."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import TruePeakAnalysis, TruePeakMeter, TruePeakSettings


def test_sine_peak_and_dbfs_are_reported() -> None:
    settings = TruePeakSettings(sample_rate=48_000)
    samples = np.sin(np.arange(4096, dtype=np.float64) * 0.13) * 0.5

    result = TruePeakMeter(settings).process(samples)

    assert result.sample_peak == pytest.approx(float(np.max(np.abs(samples))))
    assert result.true_peak >= result.sample_peak
    assert result.sample_peak_dbfs == pytest.approx(20 * np.log10(result.sample_peak))
    assert result.true_peak_dbfs == pytest.approx(20 * np.log10(result.true_peak))


def test_detects_inter_sample_peak() -> None:
    # A high-frequency tone with an unfortunate phase has a maximum between
    # original samples, which the sample peak alone misses.
    index = np.arange(512, dtype=np.float64)
    samples = np.sin(2.0 * np.pi * 0.4 * index)
    result = TruePeakMeter(TruePeakSettings(48_000)).process(samples)

    assert result.true_peak > result.sample_peak + 0.05


def test_clipped_waveform_has_expected_sample_peak() -> None:
    samples = np.asarray([-1.0, 0.0, 1.0, -0.5], dtype=np.float32)
    result = TruePeakMeter(TruePeakSettings(44_100)).process(samples)

    assert result.sample_peak == 1.0
    assert result.true_peak >= 1.0
    assert result.sample_peak_dbfs == pytest.approx(0.0)


@pytest.mark.parametrize("factor", [4, 8])
def test_supported_factors(factor: int) -> None:
    samples = np.zeros(256, dtype=np.float32)
    samples[16:240] = 0.25
    result = TruePeakMeter(
        TruePeakSettings(96_000, oversampling_factor=factor)
    ).process(samples)

    assert result.sample_peak == pytest.approx(0.25)
    assert result.true_peak > result.sample_peak
    assert result.true_peak < 0.30


def test_streaming_matches_offline_across_blocks() -> None:
    samples = np.sin(np.arange(1024, dtype=np.float32) * 0.17)
    expected = TruePeakMeter(TruePeakSettings(48_000)).process(samples)
    meter = TruePeakMeter(TruePeakSettings(48_000))
    meter.process_block(samples[:137])
    meter.process_block(samples[137:511])
    actual = meter.process_block(samples[511:])

    assert actual.sample_peak == pytest.approx(expected.sample_peak)
    # Offline processing drains the FIR tail, which can add at most a small
    # endpoint contribution. Streaming reports samples available so far.
    assert actual.true_peak == pytest.approx(expected.true_peak, abs=0.01)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype_acceptance_and_mono_stereo_parity(
    dtype: type[np.float32] | type[np.float64],
) -> None:
    mono = np.asarray(np.sin(np.arange(512) * 0.09), dtype=dtype)
    stereo = np.column_stack((mono, mono))
    mono_result = TruePeakMeter(TruePeakSettings(44_100, channels=1)).process(mono)
    stereo_result = TruePeakMeter(TruePeakSettings(44_100, channels=2)).process(stereo)

    assert mono_result.true_peak == pytest.approx(stereo_result.true_peak)
    assert mono_result.sample_peak == pytest.approx(stereo_result.sample_peak)


def test_reset_clears_stream_state() -> None:
    meter = TruePeakMeter(TruePeakSettings(48_000))
    meter.process_block(np.ones(64, dtype=np.float32))
    meter.reset()

    result = meter.process_block(np.zeros(128, dtype=np.float32))

    assert result.sample_peak == 0.0
    assert result.true_peak == 0.0
    assert result.sample_peak_dbfs == float("-inf")
    assert result.true_peak_dbfs == float("-inf")


def test_analysis_model_fields() -> None:
    analysis = TruePeakAnalysis(0.5, 0.6, -4.4, -6.0)

    assert analysis.true_peak == 0.6
    assert analysis.sample_peak == 0.5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 32_000},
        {"sample_rate": 48_000, "oversampling_factor": 2},
        {"sample_rate": 48_000, "channels": 3},
    ],
)
def test_invalid_settings(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        TruePeakSettings(**kwargs)


def test_invalid_input_shape_and_channel_count() -> None:
    meter = TruePeakMeter(TruePeakSettings(48_000, channels=2))
    with pytest.raises(ValueError):
        meter.process(np.zeros(32, dtype=np.float32))
    with pytest.raises(ValueError):
        meter.process(np.zeros((32, 3), dtype=np.float32))


def test_streaming_rejects_dtype_changes_until_reset() -> None:
    meter = TruePeakMeter(TruePeakSettings(48_000))
    samples: NDArray[np.float32] = np.zeros(32, dtype=np.float32)
    meter.process_block(samples)
    with pytest.raises(TypeError):
        meter.process_block(samples.astype(np.float64))
