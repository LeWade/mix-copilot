"""Tests for the stateful mono/stereo compressor."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import (
    Compressor,
    CompressorAnalysis,
    CompressorSettings,
    DetectorMode,
    KneeType,
)


def _sine(amplitude: float, frame_count: int = 4_800) -> NDArray[np.float32]:
    time = np.arange(frame_count, dtype=np.float64) / 48_000
    return (amplitude * np.sin(2.0 * np.pi * 1_000.0 * time)).astype(np.float32)


def _settings(
    *,
    threshold_db: float = -12.0,
    ratio: float = 4.0,
    attack_seconds: float = 0.0,
    release_seconds: float = 0.0,
    makeup_gain_db: float = 0.0,
    dry_wet_mix: float = 1.0,
    knee: KneeType = KneeType.HARD,
    detector_mode: DetectorMode = DetectorMode.PEAK,
    stereo_linked: bool = True,
    lookahead_seconds: float = 0.0,
    bypass: bool = False,
    knee_width_db: float = 6.0,
) -> CompressorSettings:
    return CompressorSettings(
        threshold_db=threshold_db,
        ratio=ratio,
        attack_seconds=attack_seconds,
        release_seconds=release_seconds,
        makeup_gain_db=makeup_gain_db,
        dry_wet_mix=dry_wet_mix,
        knee=knee,
        detector_mode=detector_mode,
        stereo_linked=stereo_linked,
        lookahead_seconds=lookahead_seconds,
        bypass=bypass,
        knee_width_db=knee_width_db,
    )


def test_compressor_reduces_signal_above_threshold() -> None:
    signal = _sine(0.8)
    compressor = Compressor(48_000, _settings())

    output = compressor.process(signal)

    assert float(np.max(np.abs(output))) < float(np.max(np.abs(signal)))
    assert float(np.max(np.abs(output))) == pytest.approx(0.335, abs=0.015)


def test_hard_and_soft_knees_have_different_threshold_transitions() -> None:
    signal = _sine(10.0 ** (-10.0 / 20.0))
    hard = Compressor(48_000, _settings(knee=KneeType.HARD)).process(signal)
    soft = Compressor(48_000, _settings(knee=KneeType.SOFT)).process(signal)

    assert float(np.max(np.abs(soft))) < float(np.max(np.abs(hard)))


def test_peak_and_rms_detectors_are_supported() -> None:
    signal = np.zeros(2_400, dtype=np.float32)
    signal[0] = 0.9
    signal[1:] = 0.2
    peak = Compressor(
        48_000,
        _settings(
            detector_mode=DetectorMode.PEAK,
            attack_seconds=0.005,
            release_seconds=0.05,
            threshold_db=-18.0,
        ),
    ).process(signal)
    rms = Compressor(
        48_000,
        _settings(
            detector_mode=DetectorMode.RMS,
            attack_seconds=0.005,
            release_seconds=0.05,
            threshold_db=-18.0,
        ),
    ).process(signal)

    assert not np.array_equal(peak, rms)
    assert np.all(np.isfinite(peak))
    assert np.all(np.isfinite(rms))


def test_stereo_linked_and_dual_mono_modes_differ_as_expected() -> None:
    left = _sine(0.8)
    right = _sine(0.1)
    stereo = np.column_stack((left, right)).astype(np.float32)
    linked = Compressor(48_000, _settings(stereo_linked=True)).process(stereo)
    dual_mono = Compressor(48_000, _settings(stereo_linked=False)).process(stereo)

    linked_right_peak = float(np.max(np.abs(linked[:, 1])))
    dual_right_peak = float(np.max(np.abs(dual_mono[:, 1])))
    assert linked_right_peak < dual_right_peak


def test_makeup_gain_and_dry_wet_mix_are_applied() -> None:
    signal = _sine(0.8)
    dry = Compressor(48_000, _settings(dry_wet_mix=0.0)).process(signal)
    wet = Compressor(48_000, _settings(makeup_gain_db=6.0)).process(signal)
    mixed = Compressor(48_000, _settings(dry_wet_mix=0.5)).process(signal)

    np.testing.assert_array_equal(dry, signal)
    assert float(np.max(np.abs(wet))) > float(np.max(np.abs(mixed)))
    assert float(np.max(np.abs(mixed))) > float(np.max(np.abs(dry))) * 0.5


def test_lookahead_delays_audio_and_streaming_blocks_match() -> None:
    signal = np.zeros(2_048, dtype=np.float32)
    signal[64] = 0.9
    settings = _settings(
        lookahead_seconds=0.002, attack_seconds=0.0, release_seconds=0.05
    )
    offline = Compressor(48_000, settings).process(signal)
    streaming_compressor = Compressor(48_000, settings)
    streamed = np.concatenate(
        (
            streaming_compressor.process(signal[:137]),
            streaming_compressor.process(signal[137:1_201]),
            streaming_compressor.process(signal[1_201:]),
        )
    )

    np.testing.assert_array_equal(streamed, offline)
    assert offline[64] == 0.0
    assert np.max(np.abs(offline)) < 0.9


def test_state_reset_repeats_result_and_analysis_is_typed() -> None:
    signal = _sine(0.7)
    compressor = Compressor(48_000, _settings(attack_seconds=0.01, release_seconds=0.1))

    output, analysis = compressor.process_with_analysis(signal)
    compressor.process(signal)
    compressor.reset()
    repeated = compressor.process(signal)

    assert isinstance(analysis, CompressorAnalysis)
    assert analysis.frames_processed == signal.size
    assert analysis.channel_layout.value == "mono"
    assert analysis.maximum_gain_reduction_db > 0.0
    np.testing.assert_array_equal(repeated, output)


def test_bypass_is_exact_and_does_not_clip_samples() -> None:
    signal = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
    compressor = Compressor(48_000, _settings(bypass=True))

    output, analysis = compressor.process_with_analysis(signal)

    np.testing.assert_array_equal(output, signal)
    assert float(np.max(np.abs(output))) == 1.5
    assert analysis.maximum_gain_reduction_db == 0.0


def test_output_shape_dtype_and_stereo_channel_independence() -> None:
    mono = _sine(0.5, frame_count=128)
    stereo = np.column_stack((mono, mono * 0.5)).astype(np.float32)
    mono_output = Compressor(48_000, _settings()).process(mono)
    stereo_output = Compressor(48_000, _settings(stereo_linked=False)).process(stereo)

    assert mono_output.shape == mono.shape
    assert stereo_output.shape == stereo.shape
    assert mono_output.dtype == np.dtype(np.float32)
    assert stereo_output.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(stereo_output[:, 0], mono_output, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio": 0.5},
        {"dry_wet_mix": 1.1},
        {"attack_seconds": -0.1},
        {"release_seconds": float("nan")},
        {"lookahead_seconds": -0.01},
        {"knee_width_db": 0.0},
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        CompressorSettings(**kwargs)  # type: ignore[arg-type]


def test_processor_rejects_bad_sample_rate_dtype_and_shape() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        Compressor(0, _settings())
    compressor = Compressor(48_000, _settings())
    with pytest.raises(TypeError, match="float32"):
        compressor.process(np.zeros(4, dtype=np.float64))
    with pytest.raises(ValueError, match="one mono or two stereo"):
        compressor.process(np.zeros((4, 3), dtype=np.float32))
