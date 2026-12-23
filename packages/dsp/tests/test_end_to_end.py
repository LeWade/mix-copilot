"""End-to-end regression scenarios for the complete DSP processing stack."""

from collections.abc import Callable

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
    OversamplingEngine,
    OversamplingFactor,
    OversamplingSettings,
    ParametricEQSettings,
)

SignalFactory = Callable[[np.random.Generator, int], np.ndarray]


def _white_noise(generator: np.random.Generator, frames: int) -> np.ndarray:
    return generator.normal(0.0, 0.1, frames)


def _pink_noise(generator: np.random.Generator, frames: int) -> np.ndarray:
    white = generator.normal(0.0, 1.0, frames)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(frames)
    spectrum[1:] /= np.sqrt(frequencies[1:])
    pink = np.asarray(np.fft.irfft(spectrum, n=frames), dtype=np.float64)
    peak = float(np.max(np.abs(pink)))
    return 0.1 * pink / peak if peak > 0 else pink


def _sweep(_generator: np.random.Generator, frames: int) -> np.ndarray:
    time = np.arange(frames, dtype=np.float64) / 48_000.0
    duration = frames / 48_000.0
    phase = 2.0 * np.pi * 30.0 * duration / np.log(18_000.0 / 30.0)
    return np.asarray(
        0.1 * np.sin(phase * (np.exp(time * np.log(18_000.0 / 30.0) / duration) - 1.0)),
        dtype=np.float64,
    )


def _silence(_generator: np.random.Generator, frames: int) -> np.ndarray:
    return np.zeros(frames)


def _impulse(_generator: np.random.Generator, frames: int) -> np.ndarray:
    samples = np.zeros(frames)
    samples[frames // 2] = 0.9
    return samples


@pytest.mark.parametrize(
    "factory",
    [_white_noise, _pink_noise, _sweep, _silence, _impulse],
    ids=["white-noise", "pink-noise", "sine-sweep", "silence", "impulse"],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 2])
def test_program_material_scenarios_preserve_finite_signal_contract(
    factory: SignalFactory,
    dtype: type[np.float32] | type[np.float64],
    channels: int,
) -> None:
    generator = np.random.default_rng(2026)
    mono = factory(generator, 8192)
    source = mono if channels == 1 else np.column_stack((mono, mono * 0.7))
    samples = np.asarray(source, dtype=dtype)
    pipeline = MasterPipeline(
        MasterPipelineSettings(sample_rate=48_000, analysis_enabled=False)
    )

    result = pipeline.process(samples)

    assert result.samples.shape == samples.shape
    assert result.samples.dtype == samples.dtype
    assert np.all(np.isfinite(result.samples))


@pytest.mark.parametrize("amplitude", [1.0, 0.95, 1e-6, 1e-10])
def test_already_mastered_loud_and_quiet_programs_remain_finite(
    amplitude: float,
) -> None:
    frames = np.arange(48_000, dtype=np.float64)
    samples = np.asarray(
        amplitude * np.sin(2.0 * np.pi * 440.0 * frames / 48_000.0), dtype=np.float32
    )
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=48_000,
            limiter_enabled=True,
            limiter_settings=LimiterSettings(
                ceiling_dbfs=-1.0, threshold_db=-1.0, lookahead_seconds=0.0
            ),
        )
    )

    first = pipeline.process(samples)
    second = pipeline.process(samples)

    assert np.all(np.isfinite(first.samples))
    assert np.array_equal(first.samples, second.samples)
    assert first.samples.shape == samples.shape
    assert first.samples.dtype == samples.dtype
    assert float(np.max(np.abs(first.samples))) <= 10 ** (-1.0 / 20.0) + 1e-6


def test_long_program_material_remains_finite_and_stable() -> None:
    generator = np.random.default_rng(12)
    samples = generator.normal(0.0, 0.03, 48_000 * 10).astype(np.float32)
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=48_000,
            compressor_enabled=True,
            compressor_settings=CompressorSettings(
                threshold_db=-24.0, ratio=3.0, attack_seconds=0.003
            ),
            analysis_enabled=False,
        )
    )

    result = pipeline.process(samples)

    assert result.samples.shape == samples.shape
    assert result.samples.dtype == np.dtype(np.float32)
    assert np.all(np.isfinite(result.samples))


def test_high_crest_factor_material_survives_full_chain_with_true_peak_ceiling() -> (
    None
):
    generator = np.random.default_rng(4)
    samples = generator.normal(0.0, 0.22, 48_000).astype(np.float32)
    samples[::997] *= 7.0
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        eq_enabled=True,
        compressor_enabled=True,
        limiter_enabled=True,
        loudness_normalizer_enabled=True,
        eq_settings=ParametricEQSettings(
            (EQBand(EQBandType.BELL, 3200.0, gain_db=-2.0, q=1.1),)
        ),
        compressor_settings=CompressorSettings(threshold_db=-20.0, ratio=4.0),
        limiter_settings=LimiterSettings(lookahead_seconds=0.0),
        loudness_normalizer_settings=LoudnessNormalizerSettings(
            target_lufs=-15.0, true_peak_ceiling=-2.0
        ),
    )

    result = MasterPipeline(settings).process(samples)

    assert result.analysis is not None
    assert np.all(np.isfinite(result.samples))
    assert result.analysis.true_peak <= 10 ** (-2.0 / 20.0) + 1e-5
    assert float(np.max(np.abs(result.samples))) <= 1.0


def test_loudness_normalization_reaches_target_within_tolerance() -> None:
    time = np.arange(48_000, dtype=np.float64) / 48_000.0
    samples = np.asarray(0.08 * np.sin(2.0 * np.pi * 997.0 * time), dtype=np.float32)
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=48_000,
            loudness_normalizer_enabled=True,
            loudness_normalizer_settings=LoudnessNormalizerSettings(
                target_lufs=-20.0, true_peak_ceiling=-1.0
            ),
        )
    )

    result = pipeline.process(samples)

    assert result.analysis is not None
    assert result.analysis.integrated_lufs == pytest.approx(-20.0, abs=0.4)


def test_oversampling_composition_and_latency_reporting() -> None:
    samples = np.sin(np.arange(4096, dtype=np.float32) * 0.03)
    oversampler = OversamplingEngine(
        OversamplingSettings(OversamplingFactor.X4, compensate_latency=True)
    )
    oversampled = oversampler.process(samples)
    result = MasterPipeline(
        MasterPipelineSettings(sample_rate=48_000, analysis_enabled=True)
    ).process(oversampled.samples)

    assert oversampled.oversampled_samples.size == samples.size * 4
    assert oversampled.processing_delay > 0
    assert oversampled.latency_samples == 0
    assert result.samples.shape == samples.shape
    assert result.analysis is not None
    assert result.analysis.processing_latency_samples == 0


def test_streaming_blocks_match_offline_and_reset_is_deterministic() -> None:
    samples = np.asarray(_white_noise(np.random.default_rng(8), 8192), dtype=np.float32)
    settings = MasterPipelineSettings(
        sample_rate=48_000,
        compressor_enabled=True,
        limiter_enabled=True,
        compressor_settings=CompressorSettings(
            threshold_db=-22.0, ratio=3.0, attack_seconds=0.002
        ),
        limiter_settings=LimiterSettings(lookahead_seconds=0.0),
        analysis_enabled=False,
    )
    pipeline = MasterPipeline(settings)
    chunks = [
        pipeline.process_block(samples[start : start + 701]).samples
        for start in range(0, samples.size, 701)
    ]
    streamed = np.concatenate(chunks)
    offline = pipeline.process(samples).samples
    pipeline.reset()
    repeated = np.concatenate(
        [
            pipeline.process_block(samples[start : start + 701]).samples
            for start in range(0, samples.size, 701)
        ]
    )

    assert np.allclose(streamed, offline, atol=1e-6)
    assert np.array_equal(streamed, repeated)
    assert streamed.shape == samples.shape


def test_analysis_reports_finite_values_and_no_nan_or_inf() -> None:
    samples = np.asarray(
        0.2 * np.sin(np.arange(8192) * (2.0 * np.pi * 440 / 48_000)),
        dtype=np.float32,
    )
    pipeline = MasterPipeline(MasterPipelineSettings(sample_rate=48_000))

    result = pipeline.process(samples)
    analysis = result.analysis

    assert analysis is not None
    assert np.all(np.isfinite(result.samples))
    assert np.isfinite(analysis.integrated_lufs)
    assert np.isfinite(analysis.short_term_lufs)
    assert np.isfinite(analysis.momentary_lufs)
    assert np.isfinite(analysis.sample_peak)
    assert np.isfinite(analysis.true_peak)
    assert analysis.spectrum is not None
    assert analysis.lra is None


def test_runtime_disable_and_whole_pipeline_bypass_are_exact() -> None:
    samples = np.asarray(np.linspace(-0.2, 0.2, 2048), dtype=np.float64)
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=48_000,
            input_gain_enabled=True,
            input_gain_db=6.0,
            output_gain_enabled=True,
            output_gain_db=-2.0,
        )
    )
    pipeline.set_bypass(True)
    bypassed = pipeline.process(samples)
    pipeline.set_bypass(False)
    pipeline.set_stage_enabled(MasterStage.INPUT_GAIN, False)
    pipeline.set_stage_enabled(MasterStage.OUTPUT_GAIN, False)
    disabled = pipeline.process(samples)

    assert np.array_equal(bypassed.samples, samples)
    assert np.array_equal(disabled.samples, samples)
