"""Parametric EQ block benchmarks."""

from collections.abc import Callable

from dsp import EQBand, EQBandType, ParametricEQ

from .benchmark_utils import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkSignal,
    matrix_results,
)


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure the existing parametric EQ processor over the common matrix."""
    return matrix_results(
        "parametric_eq",
        config,
        lambda rate, _channels: _operation(rate),
    )


def _operation(sample_rate: int) -> Callable[[BenchmarkSignal], object]:
    processor = ParametricEQ(
        sample_rate,
        (EQBand(EQBandType.BELL, min(1000.0, sample_rate * 0.4), gain_db=2.0),),
    )
    return processor.process
