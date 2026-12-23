"""Polyphase FIR oversampling block benchmarks."""

from dsp import OversamplingEngine, OversamplingFactor, OversamplingSettings

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure the 4x oversampling round trip over the common matrix."""
    return matrix_results(
        "oversampling_4x",
        config,
        lambda _rate, _channels: (
            OversamplingEngine(
                OversamplingSettings(
                    OversamplingFactor.X4, filter_length=33, compensate_latency=False
                )
            ).process_block
        ),
    )
