"""Tests for stateful, causal SOS filtering across audio blocks."""

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import (
    FilterDesigner,
    FilterProcessor,
    FilterSpec,
    FilterStateError,
    FilterType,
    InvalidFilterCoefficientsError,
)


def _processor() -> FilterProcessor:
    coefficients = FilterDesigner().design(
        FilterSpec(FilterType.LOW_PASS, sample_rate=48_000, cutoff_hz=2_000.0)
    )
    return FilterProcessor(coefficients)


def _manual_sos_impulse(
    coefficients: NDArray[np.float64], frame_count: int
) -> NDArray[np.float64]:
    """Apply a single SOS section by its difference equation."""
    section = coefficients[0]
    output = np.zeros(frame_count, dtype=np.float64)
    for frame in range(frame_count):
        input_value = 1.0 if frame == 0 else 0.0
        previous_input = 1.0 if frame == 1 else 0.0
        previous_previous_input = 1.0 if frame == 2 else 0.0
        previous_output = output[frame - 1] if frame >= 1 else 0.0
        previous_previous_output = output[frame - 2] if frame >= 2 else 0.0
        output[frame] = (
            section[0] * input_value
            + section[1] * previous_input
            + section[2] * previous_previous_input
            - section[4] * previous_output
            - section[5] * previous_previous_output
        ) / section[3]
    return output


def test_impulse_response_matches_sos_difference_equation() -> None:
    """Processor output follows the expected IIR impulse response."""
    coefficients = FilterDesigner().design(
        FilterSpec(
            FilterType.LOW_PASS,
            sample_rate=48_000,
            cutoff_hz=2_000.0,
            order=2,
        )
    )
    impulse = np.zeros(48, dtype=np.float32)
    impulse[0] = 1.0

    actual = FilterProcessor(coefficients).process(impulse)
    expected = _manual_sos_impulse(coefficients, impulse.size)

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_streaming_blocks_match_single_offline_call() -> None:
    """Arbitrary block boundaries do not change samples or filter state."""
    rng = np.random.default_rng(42)
    samples = rng.normal(0.0, 0.2, size=1_003).astype(np.float32)
    offline = _processor().process_offline(samples)
    streaming = _processor()
    chunks = [
        streaming.process(samples[start:end])
        for start, end in ((0, 1), (1, 128), (128, 777), (777, 1_003))
    ]

    np.testing.assert_array_equal(np.concatenate(chunks), offline)


def test_state_continues_across_blocks_and_reset_starts_a_new_signal() -> None:
    """The second block keeps prior history until reset explicitly clears it."""
    samples = np.zeros(64, dtype=np.float32)
    samples[0] = 1.0
    processor = _processor()

    first = processor.process(samples[:16])
    second = processor.process(samples[16:])
    processor.reset()
    repeated = processor.process_offline(samples)

    assert np.any(second != 0.0)
    np.testing.assert_array_equal(np.concatenate((first, second)), repeated)


def test_mono_and_stereo_processing_are_channel_independent() -> None:
    """Stereo processing matches two independent mono processor instances."""
    rng = np.random.default_rng(7)
    stereo = rng.normal(0.0, 0.2, size=(512, 2)).astype(np.float32)
    stereo_processor = _processor()
    stereo_output = stereo_processor.process_offline(stereo)
    left_output = _processor().process_offline(stereo[:, 0])
    right_output = _processor().process_offline(stereo[:, 1])

    np.testing.assert_array_equal(stereo_output[:, 0], left_output)
    np.testing.assert_array_equal(stereo_output[:, 1], right_output)
    assert stereo_output.dtype == np.dtype(np.float32)


def test_high_order_filter_remains_finite_for_long_signal() -> None:
    """SOS filtering avoids unstable numerical growth at high order."""
    coefficients = FilterDesigner().design(
        FilterSpec(
            FilterType.LOW_PASS,
            sample_rate=48_000,
            cutoff_hz=100.0,
            order=12,
        )
    )
    samples = (
        np.random.default_rng(11).normal(0.0, 0.1, size=100_000).astype(np.float32)
    )

    output = FilterProcessor(coefficients).process_offline(samples)

    assert np.all(np.isfinite(output))
    assert float(np.max(np.abs(output))) < 1.0


@pytest.mark.parametrize(
    "coefficients",
    [
        np.ones((6,), dtype=np.float64),
        np.full((1, 6), np.nan, dtype=np.float64),
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0, 0.0, 1.0, -2.1, 1.1]], dtype=np.float64),
    ],
)
def test_invalid_or_unstable_coefficients_are_rejected(
    coefficients: NDArray[np.float64],
) -> None:
    with pytest.raises(InvalidFilterCoefficientsError):
        FilterProcessor(coefficients)


def test_channel_count_cannot_change_until_reset() -> None:
    processor = _processor()
    processor.process(np.zeros(8, dtype=np.float32))

    with pytest.raises(FilterStateError, match="channel count changed"):
        processor.process(np.zeros((8, 2), dtype=np.float32))

    processor.reset()
    assert processor.process(np.zeros((8, 2), dtype=np.float32)).shape == (8, 2)


def test_input_validation_rejects_non_float32_and_empty_blocks() -> None:
    processor = _processor()

    with pytest.raises(TypeError, match="float32"):
        processor.process(np.zeros(8, dtype=np.float64))
    with pytest.raises(ValueError, match="at least one frame"):
        processor.process(np.zeros(0, dtype=np.float32))
