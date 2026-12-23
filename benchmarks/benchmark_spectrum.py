"""FFT spectrum analyzer block benchmarks."""

from dsp import SpectrumAnalyzer

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure the existing offline spectrum analyzer over all sample rates."""
    return matrix_results(
        "spectrum",
        config,
        lambda rate, _channels: (
            lambda samples: SpectrumAnalyzer().analyze(samples, rate)
        ),
    )
