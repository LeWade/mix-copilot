"""Limiter block benchmarks."""

from dsp import Limiter, LimiterSettings

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure limiter processing over the common matrix."""
    return matrix_results(
        "limiter",
        config,
        lambda rate, _channels: (
            Limiter(
                rate,
                LimiterSettings(
                    ceiling_dbfs=-1.0,
                    threshold_db=-2.0,
                    release_seconds=0.03,
                    lookahead_seconds=0.0,
                ),
            ).process
        ),
    )
