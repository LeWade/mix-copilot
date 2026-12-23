"""Tests for typed parametric EQ composition and stream state."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import EQBand, EQBandType, ParametricEQ


def _tone(frequency: float, frame_count: int = 48_000) -> NDArray[np.float32]:
    time = np.arange(frame_count, dtype=np.float64) / 48_000
    return np.sin(2.0 * np.pi * frequency * time).astype(np.float32)


def _amplitude(samples: NDArray[np.float32], frequency: float) -> float:
    settled = samples[4_800:]
    spectrum = np.fft.rfft(settled)
    bin_index = round(frequency * settled.size / 48_000)
    return float(2.0 * abs(spectrum[bin_index]) / settled.size)


def test_zero_bands_bypass_without_changing_samples() -> None:
    samples = np.random.default_rng(1).normal(size=(512, 2)).astype(np.float32)

    result = ParametricEQ(48_000, []).process(samples)

    np.testing.assert_array_equal(result, samples)
    assert result.shape == samples.shape
    assert result.dtype == np.dtype(np.float32)


def test_single_bell_band_boosts_its_center_frequency() -> None:
    eq = ParametricEQ(
        48_000,
        [EQBand(EQBandType.BELL, frequency=1_000.0, gain_db=6.0, q=1.0)],
    )

    result = eq.process(_tone(1_000.0))

    assert _amplitude(result, 1_000.0) == pytest.approx(10 ** (6.0 / 20), rel=0.03)


def test_multiple_bands_cascade_and_boost_distinct_regions() -> None:
    samples = (_tone(500.0) + _tone(2_000.0)).astype(np.float32)
    eq = ParametricEQ(
        48_000,
        [
            EQBand(EQBandType.BELL, frequency=500.0, gain_db=4.0, q=1.2),
            EQBand(EQBandType.BELL, frequency=2_000.0, gain_db=5.0, q=1.1),
        ],
    )

    result = eq.process(samples)

    assert _amplitude(result, 500.0) > 1.4
    assert _amplitude(result, 2_000.0) > 1.6


def test_mono_stereo_shape_and_dtype_are_preserved() -> None:
    eq = ParametricEQ(
        48_000,
        [EQBand(EQBandType.LOW_SHELF, frequency=200.0, gain_db=3.0)],
    )
    mono = _tone(500.0, frame_count=4_096)
    stereo = np.column_stack((mono, _tone(4_000.0, frame_count=4_096))).astype(
        np.float32
    )

    mono_output = eq.process(mono)
    eq.reset()
    stereo_output = eq.process(stereo)

    assert mono_output.shape == mono.shape
    assert stereo_output.shape == stereo.shape
    assert mono_output.dtype == np.dtype(np.float32)
    assert stereo_output.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(stereo_output[:, 0], mono_output, rtol=1e-6, atol=1e-7)


def test_disabled_bands_are_skipped() -> None:
    samples = _tone(1_000.0, frame_count=4_096)
    eq = ParametricEQ(
        48_000,
        [
            EQBand(
                EQBandType.BELL,
                frequency=1_000.0,
                gain_db=12.0,
                q=1.0,
                enabled=False,
            )
        ],
    )

    np.testing.assert_array_equal(eq.process(samples), samples)


def test_reset_restarts_state_and_processing_is_deterministic() -> None:
    samples = np.zeros(256, dtype=np.float32)
    samples[0] = 1.0
    eq = ParametricEQ(
        48_000,
        [EQBand(EQBandType.HIGH_PASS, frequency=300.0, q=0.9)],
    )
    expected = ParametricEQ(
        48_000,
        [EQBand(EQBandType.HIGH_PASS, frequency=300.0, q=0.9)],
    ).process(samples)

    first = eq.process(samples)
    eq.process(np.zeros(128, dtype=np.float32))
    eq.reset()
    repeated = eq.process(samples)

    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(repeated, expected)


def test_cascaded_bands_preserve_state_across_streaming_blocks() -> None:
    """Processing EQ blocks in sequence matches processing their concatenation."""
    rng = np.random.default_rng(23)
    samples = rng.normal(0.0, 0.1, size=(1_024, 2)).astype(np.float32)
    bands = [
        EQBand(EQBandType.LOW_SHELF, frequency=250.0, gain_db=2.0),
        EQBand(EQBandType.BELL, frequency=1_500.0, gain_db=-3.0, q=1.2),
    ]
    complete = ParametricEQ(48_000, bands).process(samples)
    streaming_eq = ParametricEQ(48_000, bands)
    streamed = np.concatenate(
        (streaming_eq.process(samples[:97]), streaming_eq.process(samples[97:])),
        axis=0,
    )

    np.testing.assert_array_equal(streamed, complete)


@pytest.mark.parametrize(
    ("band_type", "first_frequency", "second_frequency", "boost_first"),
    [
        (EQBandType.LOW_SHELF, 100.0, 8_000.0, True),
        (EQBandType.HIGH_SHELF, 100.0, 8_000.0, False),
    ],
)
def test_shelf_bands_apply_gain_in_expected_region(
    band_type: EQBandType,
    first_frequency: float,
    second_frequency: float,
    boost_first: bool,
) -> None:
    eq = ParametricEQ(48_000, [EQBand(band_type, frequency=1_000.0, gain_db=6.0)])
    first = _amplitude(eq.process(_tone(first_frequency)), first_frequency)
    eq.reset()
    second = _amplitude(eq.process(_tone(second_frequency)), second_frequency)

    assert (first > second) is boost_first


def test_notch_attenuates_center_and_allpass_preserves_magnitude() -> None:
    tone = _tone(1_000.0)
    notch = ParametricEQ(48_000, [EQBand(EQBandType.NOTCH, frequency=1_000.0, q=3.0)])
    allpass = ParametricEQ(
        48_000, [EQBand(EQBandType.ALL_PASS, frequency=1_000.0, q=0.8)]
    )

    notched = notch.process(tone)
    passed = allpass.process(tone)

    assert _amplitude(notched, 1_000.0) < 0.02
    assert _amplitude(passed, 1_000.0) == pytest.approx(1.0, rel=0.02)


def test_parametric_lowpass_and_highpass_attenuate_opposite_regions() -> None:
    low_pass = ParametricEQ(48_000, [EQBand(EQBandType.LOW_PASS, frequency=1_000.0)])
    high_pass = ParametricEQ(48_000, [EQBand(EQBandType.HIGH_PASS, frequency=1_000.0)])

    low_retained = _amplitude(low_pass.process(_tone(100.0)), 100.0)
    low_pass.reset()
    low_rejected = _amplitude(low_pass.process(_tone(8_000.0)), 8_000.0)
    high_rejected = _amplitude(high_pass.process(_tone(100.0)), 100.0)
    high_pass.reset()
    high_retained = _amplitude(high_pass.process(_tone(8_000.0)), 8_000.0)

    assert low_retained > 0.9
    assert low_rejected < 0.1
    assert high_rejected < 0.1
    assert high_retained > 0.9
