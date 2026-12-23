"""Tests for the polyphase oversampling engine."""

import numpy as np
import pytest

from dsp import OversamplingEngine, OversamplingFactor, OversamplingSettings


@pytest.mark.parametrize("factor", list(OversamplingFactor))
def test_supported_factors_and_high_rate_frame_count(
    factor: OversamplingFactor,
) -> None:
    samples = np.zeros(128, dtype=np.float32)
    result = OversamplingEngine(
        OversamplingSettings(factor=factor, compensate_latency=False)
    ).process(samples)

    assert result.effective_factor is factor
    assert result.oversampled_samples.shape == (128 * int(factor),)
    assert result.samples.shape == samples.shape
    assert result.samples.dtype == samples.dtype


def test_one_x_is_passthrough() -> None:
    samples = np.linspace(-0.5, 0.5, 97, dtype=np.float64)
    result = OversamplingEngine(OversamplingSettings(OversamplingFactor.X1)).process(
        samples
    )

    assert np.array_equal(result.samples, samples)
    assert np.array_equal(result.oversampled_samples, samples)
    assert result.processing_delay == 0
    assert result.latency_samples == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 2])
def test_mono_stereo_dtype_and_channel_count_are_preserved(
    dtype: type[np.float32] | type[np.float64], channels: int
) -> None:
    mono = np.sin(np.arange(512, dtype=np.float64) * 0.08)
    samples = np.asarray(
        mono if channels == 1 else np.column_stack((mono, mono * 0.5)), dtype=dtype
    )
    result = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=False)
    ).process(samples)

    assert result.samples.shape == samples.shape
    assert result.oversampled_samples.shape[1:] == samples.shape[1:]
    assert result.samples.dtype == samples.dtype
    assert result.oversampled_samples.dtype == samples.dtype


def test_streaming_blocks_match_causal_offline_processing() -> None:
    samples = np.sin(np.arange(1024, dtype=np.float32) * 0.067)
    settings = OversamplingSettings(OversamplingFactor.X4, compensate_latency=False)
    expected = OversamplingEngine(settings).process(samples)
    engine = OversamplingEngine(settings)
    first = engine.process_block(samples[:111])
    second = engine.process_block(samples[111:700])
    third = engine.process_block(samples[700:])
    joined = np.concatenate((first.samples, second.samples, third.samples))
    joined_high = np.concatenate(
        (
            first.oversampled_samples,
            second.oversampled_samples,
            third.oversampled_samples,
        )
    )

    assert np.allclose(joined, expected.samples, atol=1e-6)
    assert np.allclose(joined_high, expected.oversampled_samples, atol=1e-6)


def test_offline_latency_compensation_reduces_impulse_delay() -> None:
    samples = np.zeros(256, dtype=np.float64)
    samples[64] = 1.0
    raw = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=False)
    ).process(samples)
    compensated = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=True)
    ).process(samples)
    raw_peak = int(np.argmax(np.abs(raw.samples)))
    compensated_peak = int(np.argmax(np.abs(compensated.samples)))

    assert raw_peak > 64
    assert compensated_peak < raw_peak
    assert compensated.latency_samples == 0
    assert compensated.processing_delay == raw.processing_delay


def test_impulse_response_is_symmetric_and_does_not_invert_phase() -> None:
    samples = np.zeros(512, dtype=np.float64)
    samples[128] = 1.0
    result = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X2, compensate_latency=False)
    ).process(samples)
    peak_index = int(np.argmax(np.abs(result.samples)))
    response = result.samples[peak_index - 40 : peak_index + 41]

    assert float(np.max(result.samples)) > 0.0
    assert abs(float(np.sum(result.samples))) > 0.5
    assert np.allclose(response, response[::-1], atol=1e-12)


def test_frequency_is_preserved_in_round_trip() -> None:
    rate = 48_000
    frequency = 997.0
    samples = np.sin(2.0 * np.pi * frequency * np.arange(rate) / rate).astype(
        np.float32
    )
    result = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X8, compensate_latency=True)
    ).process(samples)
    measured = np.fft.rfftfreq(result.samples.size, 1.0 / rate)[
        int(np.argmax(np.abs(np.fft.rfft(result.samples))))
    ]

    assert measured == pytest.approx(frequency, abs=1.0)
    assert float(np.max(np.abs(result.samples))) > 0.9


def test_reset_clears_stream_state() -> None:
    engine = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=False)
    )
    engine.process_block(np.ones(64, dtype=np.float32))
    engine.reset()
    after_reset = engine.process_block(np.zeros(64, dtype=np.float32))
    fresh = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=False)
    ).process_block(np.zeros(64, dtype=np.float32))

    assert np.array_equal(after_reset.samples, fresh.samples)
    assert np.array_equal(after_reset.oversampled_samples, fresh.oversampled_samples)


def test_stream_rejects_channel_or_dtype_change_until_reset() -> None:
    engine = OversamplingEngine(OversamplingSettings(OversamplingFactor.X2))
    engine.process_block(np.zeros((32, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="channel count"):
        engine.process_block(np.zeros(32, dtype=np.float32))
    with pytest.raises(TypeError, match="dtype changed"):
        engine.process_block(np.zeros((32, 2), dtype=np.float64))


@pytest.mark.parametrize(
    "settings",
    [
        {"factor": 3},
        {"factor": OversamplingFactor.X2, "filter_length": 8},
        {"factor": OversamplingFactor.X4, "filter_length": 5},
    ],
)
def test_invalid_settings(settings: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        OversamplingSettings(**settings)  # type: ignore[arg-type]
