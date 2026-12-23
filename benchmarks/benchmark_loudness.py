"""BS.1770 loudness analyzer block benchmarks."""

from dsp import LUFSAnalyzer

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results

_SUPPORTED = frozenset({44_100, 48_000, 96_000})


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure LUFS analysis and record unsupported sample rates."""
    return matrix_results(
        "loudness",
        config,
        lambda rate, _channels: lambda samples: LUFSAnalyzer().analyze(samples, rate),
        lambda rate: (
            None if rate in _SUPPORTED else "LUFSAnalyzer does not support 192000 Hz"
        ),
    )
