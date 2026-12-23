"""Full master-bus pipeline benchmarks."""

from collections.abc import Callable

from dsp import (
    CompressorSettings,
    EQBand,
    EQBandType,
    LimiterSettings,
    LoudnessNormalizerSettings,
    MasterPipeline,
    MasterPipelineSettings,
    OversamplingEngine,
    OversamplingFactor,
    OversamplingSettings,
    ParametricEQSettings,
)

from .benchmark_utils import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkSignal,
    matrix_results,
)

_SUPPORTED = frozenset({44_100, 48_000, 96_000})


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure oversampling followed by the full mastering pipeline."""
    return matrix_results(
        "master_pipeline",
        config,
        _operation,
        lambda rate: (
            None
            if rate in _SUPPORTED
            else "MasterPipeline dependencies do not support 192000 Hz"
        ),
        lambda rate: round((0.0015 + 0.001) * rate),
    )


def _operation(sample_rate: int, _channels: int) -> Callable[[BenchmarkSignal], object]:
    oversampler = OversamplingEngine(
        OversamplingSettings(
            OversamplingFactor.X2, filter_length=17, compensate_latency=False
        )
    )
    pipeline = MasterPipeline(
        MasterPipelineSettings(
            sample_rate=sample_rate,
            eq_enabled=True,
            compressor_enabled=True,
            limiter_enabled=True,
            loudness_normalizer_enabled=True,
            eq_settings=ParametricEQSettings(
                (EQBand(EQBandType.BELL, 1000.0, gain_db=1.0),)
            ),
            compressor_settings=CompressorSettings(
                threshold_db=-12.0,
                ratio=2.0,
                attack_seconds=0.005,
                lookahead_seconds=0.0015,
            ),
            limiter_settings=LimiterSettings(lookahead_seconds=0.001),
            loudness_normalizer_settings=LoudnessNormalizerSettings(
                target_lufs=-16.0, true_peak_ceiling=-1.0
            ),
        )
    )

    def process(samples: BenchmarkSignal) -> object:
        oversampled = oversampler.process_block(samples)
        return pipeline.process_block(oversampled.samples)

    return process
