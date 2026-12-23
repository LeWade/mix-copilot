"""Coverage for configurable master-bus processor composition."""

import numpy as np
import pytest

from dsp import (
    CompressorSettings,
    EQBand,
    EQBandType,
    LimiterSettings,
    LoudnessNormalizerSettings,
    MasterPipeline,
    MasterPipelineSettings,
    MasterStage,
    ParametricEQSettings,
)


def _signal(
    dtype: type[np.float32] | type[np.float64], channels: int = 1, frames: int = 4096
) -> np.ndarray:
    time = np.arange(frames, dtype=np.float64) / 48_000.0
    mono = 0.6 * np.sin(2.0 * np.pi * 997.0 * time)
    return np.asarray(
        mono if channels == 1 else np.column_stack((mono, mono * 0.8)), dtype=dtype
    )


def test_empty_pipeline_is_pass_through_with_analysis() -> None:
    samples = _signal(np.float32)
    result = MasterPipeline(MasterPipelineSettings(sample_rate=48_000)).process(samples)

    assert np.array_equal(result.samples, samples)
    assert result.analysis is not None
    assert result.analysis.integrated_lufs < 0.0
    assert result.analysis.spectrum is not None
    assert result.analysis.lra is None


def test_eq_only_stage_changes_signal() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        eq_enabled=True,
        eq_settings=ParametricEQSettings(
            (EQBand(EQBandType.LOW_SHELF, frequency=800.0, gain_db=-6.0),)
        ),
    )
    samples = _signal(np.float32)

    result = MasterPipeline(settings).process(samples)

    assert not np.allclose(result.samples, samples)


def test_compressor_only_reports_gain_reduction() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        compressor_enabled=True,
        compressor_settings=CompressorSettings(
            threshold_db=-30.0, ratio=8.0, attack_seconds=0.0
        ),
    )
    result = MasterPipeline(settings).process(_signal(np.float32))

    assert result.analysis is not None
    assert result.analysis.gain_reduction_db > 0.0


def test_limiter_only_applies_configured_sample_ceiling() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        limiter_enabled=True,
        limiter_settings=LimiterSettings(
            ceiling_dbfs=-6.0, threshold_db=-6.0, lookahead_seconds=0.0
        ),
    )
    result = MasterPipeline(settings).process(_signal(np.float32))

    assert float(np.max(np.abs(result.samples))) <= 10 ** (-6.0 / 20.0) + 1e-6


def test_loudness_stage_normalizes_block() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        loudness_normalizer_enabled=True,
        loudness_normalizer_settings=LoudnessNormalizerSettings(
            target_lufs=-12.0, true_peak_ceiling=-1.0
        ),
    )
    source = _signal(np.float32, frames=48_000) * np.float32(0.1)

    result = MasterPipeline(settings).process(source)

    assert result.samples.shape == source.shape
    assert float(np.sqrt(np.mean(np.square(result.samples)))) > float(
        np.sqrt(np.mean(np.square(source)))
    )


def test_full_chain_runs_all_configured_stages() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        input_gain_db=-3.0,
        output_gain_db=-1.0,
        input_gain_enabled=True,
        eq_enabled=True,
        compressor_enabled=True,
        limiter_enabled=True,
        output_gain_enabled=True,
        eq_settings=ParametricEQSettings(
            (EQBand(EQBandType.BELL, frequency=1600.0, gain_db=-2.0, q=1.0),)
        ),
        compressor_settings=CompressorSettings(threshold_db=-20.0, ratio=3.0),
        limiter_settings=LimiterSettings(lookahead_seconds=0.0),
    )

    result = MasterPipeline(settings).process(_signal(np.float32, channels=2))

    assert result.samples.shape == (4096, 2)
    assert result.analysis is not None
    assert result.analysis.spectrum is not None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 2])
def test_dtype_and_channel_layout_are_preserved(
    dtype: type[np.float32] | type[np.float64], channels: int
) -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        eq_enabled=True,
        compressor_enabled=True,
        limiter_enabled=True,
        eq_settings=ParametricEQSettings(
            (EQBand(EQBandType.HIGH_SHELF, 8000.0, gain_db=-1.0),)
        ),
        limiter_settings=LimiterSettings(lookahead_seconds=0.0),
    )
    samples = _signal(dtype, channels)

    result = MasterPipeline(settings).process(samples)

    assert result.samples.dtype == samples.dtype
    assert result.samples.shape == samples.shape


def test_entire_pipeline_bypass_and_stage_bypass() -> None:
    samples = _signal(np.float32)
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=48_000,
            input_gain_db=6.0,
            input_gain_enabled=True,
            bypass=True,
        )
    )
    bypassed = pipeline.process(samples)
    pipeline.set_bypass(False)
    enabled = pipeline.process_block(samples)

    assert np.array_equal(bypassed.samples, samples)
    assert not np.allclose(enabled.samples, samples)
    pipeline.set_stage_enabled(MasterStage.INPUT_GAIN, False)
    disabled = pipeline.process(samples)
    assert np.array_equal(disabled.samples, samples)


def test_runtime_enable_disable_changes_stage_output() -> None:
    samples = _signal(np.float32)
    pipeline = MasterPipeline(
        MasterPipelineSettings(sample_rate=48_000, input_gain_db=3.0)
    )
    pipeline.set_stage_enabled("input_gain", True)
    enabled = pipeline.process_block(samples)
    pipeline.set_stage_enabled(MasterStage.INPUT_GAIN, False)
    disabled = pipeline.process_block(samples)

    assert not np.allclose(enabled.samples, disabled.samples)


def test_stage_order_places_output_gain_after_compressor() -> None:
    samples = _signal(np.float32)
    base = MasterPipelineSettings(
        sample_rate=48_000,
        compressor_enabled=True,
        compressor_settings=CompressorSettings(
            threshold_db=-24.0, ratio=4.0, attack_seconds=0.0, release_seconds=0.0
        ),
    )
    compressed = MasterPipeline(base).process(samples).samples
    final = (
        MasterPipeline(
            MasterPipelineSettings(
                sample_rate=48_000,
                compressor_enabled=True,
                output_gain_enabled=True,
                output_gain_db=-6.0,
                compressor_settings=base.compressor_settings,
            )
        )
        .process(samples)
        .samples
    )

    assert np.allclose(final, compressed * np.float32(10 ** (-6 / 20)), atol=1e-6)


def test_streaming_state_and_offline_reset() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        compressor_enabled=True,
        compressor_settings=CompressorSettings(threshold_db=-30.0, attack_seconds=0.0),
    )
    samples = _signal(np.float32)
    pipeline = MasterPipeline(settings)
    first = pipeline.process_block(samples[:2048])
    second = pipeline.process_block(samples[2048:])
    streamed = np.concatenate((first.samples, second.samples))
    offline = pipeline.process(samples)

    assert streamed.shape == samples.shape
    assert offline.samples.shape == samples.shape
    assert np.allclose(streamed, offline.samples, atol=1e-6)
    pipeline.reset()
    reset_output = pipeline.process_block(samples)
    assert np.array_equal(reset_output.samples, offline.samples)


def test_analysis_contains_all_supported_readings() -> None:
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        compressor_enabled=True,
        limiter_enabled=True,
        limiter_settings=LimiterSettings(lookahead_seconds=0.01),
    )
    result = MasterPipeline(settings).process(_signal(np.float32))
    analysis = result.analysis

    assert analysis is not None
    assert np.isfinite(analysis.integrated_lufs)
    assert np.isfinite(analysis.short_term_lufs)
    assert np.isfinite(analysis.momentary_lufs)
    assert analysis.lra is None
    assert analysis.sample_peak > 0.0
    assert analysis.true_peak >= analysis.sample_peak
    assert analysis.spectrum is not None
    assert analysis.processing_latency_samples == 480


def test_analysis_can_be_disabled() -> None:
    result = MasterPipeline(
        MasterPipelineSettings(sample_rate=48_000, analysis_enabled=False)
    ).process(_signal(np.float32))

    assert result.analysis is None


def test_runtime_channel_change_requires_reset() -> None:
    pipeline = MasterPipeline(MasterPipelineSettings(sample_rate=48_000))
    pipeline.process_block(_signal(np.float32, channels=1))
    with pytest.raises(ValueError, match="channel count"):
        pipeline.process_block(_signal(np.float32, channels=2))
