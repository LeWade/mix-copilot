"""Compressor block benchmarks."""

from dsp import Compressor, CompressorSettings

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure stateful compressor processing over the common matrix."""
    return matrix_results(
        "compressor",
        config,
        lambda rate, _channels: (
            Compressor(
                rate,
                CompressorSettings(threshold_db=-12.0, ratio=3.0, attack_seconds=0.005),
            ).process
        ),
    )
