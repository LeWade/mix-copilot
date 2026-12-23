"""Tests for offline and streaming loudness normalization."""

import numpy as np
import pytest

from dsp import (
    LoudnessNormalizer,
    LoudnessNormalizerSettings,
    TruePeakMeter,
    TruePeakSettings,
)
from dsp.limiter import Limiter


def _tone(
    dtype: type[np.float32] | type[np.float64],
    *,
    channels: int = 1,
    amplitude: float = 0.1,
) -> np.ndarray:
    frames = np.arange(48_000, dtype=np.float64)
    mono = amplitude * np.sin(2.0 * np.pi * 997.0 * frames / 48_000.0)
    signal = mono if channels == 1 else np.column_stack((mono, mono * 0.8))
    return np.asarray(signal, dtype=dtype)


def test_offline_normalization_reaches_target_within_tolerance() -> None:
    signal = _tone(np.float32, amplitude=0.1)
    normalizer = LoudnessNormalizer(
        48_000,
        LoudnessNormalizerSettings(target_lufs=-20.0, true_peak_ceiling=-1.0),
    )

    result = normalizer.normalize(signal)
    after_lufs = normalizer._lufs.analyze(
        np.asarray(result.samples, dtype=np.float32), 48_000
    ).integrated_lufs

    assert after_lufs == pytest.approx(-20.0, abs=0.25)
    assert result.applied_gain_db > 0.0
    assert result.samples.dtype == np.dtype(np.float32)


def test_tp_ceiling_is_respected_when_limiter_is_disabled() -> None:
    signal = _tone(np.float64, amplitude=0.7)
    normalizer = LoudnessNormalizer(
        48_000,
        LoudnessNormalizerSettings(
            target_lufs=-8.0, true_peak_ceiling=-3.0, use_limiter=False
        ),
    )

    result = normalizer.normalize(signal)

    assert result.true_peak_after <= 10 ** (-3.0 / 20.0) + 1e-6
    assert result.samples.dtype == np.dtype(np.float64)
    assert not result.limited


def test_limiter_is_used_only_when_true_peak_would_exceed_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original_process = Limiter.process

    def counted_process(self: Limiter, samples: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original_process(self, samples)

    monkeypatch.setattr(Limiter, "process", counted_process)
    samples = _tone(np.float32, amplitude=0.05)
    settings = LoudnessNormalizerSettings(target_lufs=-1.0, true_peak_ceiling=-1.0)
    normalizer = LoudnessNormalizer(48_000, settings)

    safe = normalizer.normalize(samples)
    unsafe_normalizer = LoudnessNormalizer(48_000, settings)
    unsafe = unsafe_normalizer.normalize(_tone(np.float32, amplitude=0.8))

    assert not safe.limited
    assert unsafe.limited
    assert calls == 1


def test_streaming_blocks_preserve_state_and_dtype() -> None:
    normalizer = LoudnessNormalizer(
        48_000, LoudnessNormalizerSettings(target_lufs=-18.0)
    )
    block = _tone(np.float64)[:24_000]
    first = normalizer.process_block(block)
    second = normalizer.process_block(block)

    assert first.samples.shape == block.shape
    assert second.samples.shape == block.shape
    assert first.samples.dtype == np.dtype(np.float64)
    assert second.samples.dtype == np.dtype(np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 2])
def test_mono_stereo_dtype_and_shape_are_preserved(
    dtype: type[np.float32] | type[np.float64], channels: int
) -> None:
    signal = _tone(dtype, channels=channels)
    result = LoudnessNormalizer(48_000, LoudnessNormalizerSettings()).normalize(signal)

    assert result.samples.shape == signal.shape
    assert result.samples.dtype == signal.dtype
    assert np.all(np.isfinite(result.samples))


def test_silence_is_not_amplified() -> None:
    signal = np.zeros(48_000, dtype=np.float32)
    result = LoudnessNormalizer(48_000, LoudnessNormalizerSettings()).normalize(signal)

    assert result.measured_lufs == float("-inf")
    assert result.applied_gain_db == 0.0
    assert result.true_peak_before == 0.0
    assert result.true_peak_after == 0.0
    assert np.array_equal(result.samples, signal)
    assert not result.limited


def test_already_normalized_signal_uses_near_unity_gain() -> None:
    normalizer = LoudnessNormalizer(
        48_000, LoudnessNormalizerSettings(target_lufs=-20.0)
    )
    source = _tone(np.float32, amplitude=0.1)
    measured = normalizer._lufs.analyze(source, 48_000).integrated_lufs
    result = normalizer.normalize(source * np.float32(10 ** ((-20 - measured) / 20)))

    assert result.applied_gain_db == pytest.approx(0.0, abs=0.25)
    assert not result.limited


def test_negative_gain_is_applied_for_hot_signal() -> None:
    normalizer = LoudnessNormalizer(
        48_000, LoudnessNormalizerSettings(target_lufs=-20.0)
    )

    result = normalizer.normalize(_tone(np.float32, amplitude=0.8))

    assert result.applied_gain_db < 0.0


def test_true_peak_meter_is_public_and_after_peak_matches() -> None:
    signal = _tone(np.float32, amplitude=0.2)
    settings = LoudnessNormalizerSettings(target_lufs=-18.0)
    result = LoudnessNormalizer(48_000, settings).normalize(signal)
    reference = TruePeakMeter(TruePeakSettings(48_000)).process(result.samples)

    assert result.true_peak_after == pytest.approx(reference.true_peak)


def test_reset_allows_channel_and_dtype_change() -> None:
    normalizer = LoudnessNormalizer(48_000, LoudnessNormalizerSettings())
    normalizer.process_block(_tone(np.float32)[:4096])
    normalizer.reset()

    stereo = _tone(np.float64, channels=2)[:4096]
    result = normalizer.process_block(stereo)

    assert result.samples.shape == stereo.shape
    assert result.samples.dtype == np.dtype(np.float64)
