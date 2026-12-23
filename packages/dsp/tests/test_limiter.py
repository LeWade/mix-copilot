"""Tests for the stateful sample-peak brickwall limiter."""

from math import exp, log

import numpy as np
import pytest
from numpy.typing import NDArray

from dsp import Limiter, LimiterAnalysis, LimiterSettings


def _tone(
    amplitude: float, frequency: float = 1_000.0, frame_count: int = 4_800
) -> NDArray[np.float32]:
    times = np.arange(frame_count, dtype=np.float64) / 48_000
    return (amplitude * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)


def _ceiling_linear(ceiling_dbfs: float) -> float:
    return exp(log(10.0) * ceiling_dbfs / 20.0)


@pytest.mark.parametrize("stereo_linked", [True, False])
def test_sample_peak_never_exceeds_ceiling_for_mono_or_stereo(
    stereo_linked: bool,
) -> None:
    rng = np.random.default_rng(42)
    stereo = rng.normal(0.0, 1.5, size=(2_048, 2)).astype(np.float32)
    ceiling_dbfs = -1.0
    limiter = Limiter(
        48_000,
        LimiterSettings(
            ceiling_dbfs=ceiling_dbfs,
            threshold_db=-2.0,
            lookahead_seconds=0.003,
            stereo_linked=stereo_linked,
        ),
    )

    output = limiter.process(stereo)

    assert output.shape == stereo.shape
    assert output.dtype == np.dtype(np.float32)
    assert float(np.max(np.abs(output))) <= _ceiling_linear(ceiling_dbfs)


def test_threshold_requests_reduction_below_output_ceiling() -> None:
    ceiling_dbfs = -1.0
    threshold_db = -8.0
    limiter = Limiter(
        48_000,
        LimiterSettings(
            ceiling_dbfs=ceiling_dbfs,
            threshold_db=threshold_db,
            release_seconds=0.0,
        ),
    )

    output = limiter.process(_tone(0.8))

    peak = float(np.max(np.abs(output)))
    assert peak <= _ceiling_linear(ceiling_dbfs)
    assert peak == pytest.approx(_ceiling_linear(threshold_db), abs=0.002)


def test_linked_stereo_reduces_quiet_channel_with_loud_channel() -> None:
    stereo = np.column_stack((_tone(0.8), _tone(0.1))).astype(np.float32)
    settings = LimiterSettings(
        ceiling_dbfs=-1.0,
        threshold_db=-18.0,
        release_seconds=0.02,
        stereo_linked=True,
    )
    dual_settings = LimiterSettings(
        ceiling_dbfs=-1.0,
        threshold_db=-18.0,
        release_seconds=0.02,
        stereo_linked=False,
    )
    linked = Limiter(48_000, settings).process(stereo)
    dual_mono = Limiter(48_000, dual_settings).process(stereo)

    assert float(np.max(np.abs(linked[:, 1]))) < float(np.max(np.abs(dual_mono[:, 1])))


def test_streaming_blocks_match_single_block_and_reset_is_deterministic() -> None:
    rng = np.random.default_rng(9)
    samples = rng.normal(0.0, 1.0, size=(3_007, 2)).astype(np.float32)
    settings = LimiterSettings(
        ceiling_dbfs=-1.5,
        threshold_db=-3.0,
        release_seconds=0.03,
        lookahead_seconds=0.004,
    )
    complete_limiter = Limiter(48_000, settings)
    expected = complete_limiter.process(samples)
    streaming_limiter = Limiter(48_000, settings)
    chunks = [
        streaming_limiter.process(samples[:17]),
        streaming_limiter.process(samples[17:1_011]),
        streaming_limiter.process(samples[1_011:]),
    ]
    streamed = np.concatenate(chunks, axis=0)
    streaming_limiter.reset()
    repeated = streaming_limiter.process(samples)

    np.testing.assert_array_equal(streamed, expected)
    np.testing.assert_array_equal(repeated, expected)


def test_optional_attack_and_lookahead_are_supported() -> None:
    signal = np.zeros(2_048, dtype=np.float32)
    signal[100] = 1.0
    limiter = Limiter(
        48_000,
        LimiterSettings(
            ceiling_dbfs=-2.0,
            threshold_db=-2.0,
            attack_seconds=None,
            release_seconds=0.05,
            lookahead_seconds=0.002,
        ),
    )

    output = limiter.process(signal)

    assert output.shape == signal.shape
    assert float(np.max(np.abs(output))) <= _ceiling_linear(-2.0)
    assert output[100] == 0.0


def test_bypass_passes_safe_audio_and_keeps_ceiling_protection() -> None:
    samples = np.array([0.25, -0.5, 1.5, -1.5], dtype=np.float32)
    limiter = Limiter(
        48_000,
        LimiterSettings(ceiling_dbfs=-1.0, threshold_db=-1.0, bypass=True),
    )

    output, analysis = limiter.process_with_analysis(samples)

    assert output[:2].tolist() == samples[:2].tolist()
    assert float(np.max(np.abs(output))) <= _ceiling_linear(-1.0)
    assert isinstance(analysis, LimiterAnalysis)
    assert analysis.maximum_gain_reduction_db > 0.0


def test_analysis_reports_gain_reduction_and_channel_layout() -> None:
    limiter = Limiter(
        48_000,
        LimiterSettings(ceiling_dbfs=-1.0, threshold_db=-3.0, release_seconds=0.01),
    )
    stereo = np.column_stack((_tone(0.9), _tone(0.4))).astype(np.float32)

    output, analysis = limiter.process_with_analysis(stereo)

    assert analysis.frames_processed == stereo.shape[0]
    assert analysis.channel_layout.value == "stereo"
    assert analysis.input_peak == pytest.approx(0.9, abs=1e-6)
    assert analysis.output_peak == pytest.approx(float(np.max(np.abs(output))))
    assert analysis.maximum_gain_reduction_db > 0.0
    assert analysis.mean_gain_reduction_db > 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ceiling_dbfs": 0.1},
        {"ceiling_dbfs": float("nan")},
        {"threshold_db": float("inf")},
        {"release_seconds": -0.1},
        {"attack_seconds": -0.1},
        {"lookahead_seconds": -0.001},
    ],
)
def test_invalid_settings_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        LimiterSettings(**kwargs)  # type: ignore[arg-type]


def test_invalid_rate_dtype_shape_and_channel_change_are_rejected() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        Limiter(0, LimiterSettings())
    limiter = Limiter(48_000, LimiterSettings())
    with pytest.raises(TypeError, match="float32"):
        limiter.process(np.zeros(4, dtype=np.float64))
    with pytest.raises(ValueError, match="one mono or two stereo"):
        limiter.process(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="samples must be finite"):
        limiter.process(np.array([np.nan], dtype=np.float32))

    limiter.process(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="channel count changed"):
        limiter.process(np.zeros((4, 2), dtype=np.float32))
    limiter.reset()
    assert limiter.process(np.zeros((4, 2), dtype=np.float32)).shape == (4, 2)
