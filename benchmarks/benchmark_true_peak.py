"""ITU true-peak meter block benchmarks."""

from dsp import TruePeakMeter, TruePeakSettings

from .benchmark_utils import BenchmarkConfig, BenchmarkResult, matrix_results

_SUPPORTED = frozenset({44_100, 48_000, 96_000})


def run(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Measure true-peak metering and mark unsupported rates explicitly."""
    return matrix_results(
        "true_peak",
        config,
        lambda rate, channels: (
            TruePeakMeter(TruePeakSettings(rate, channels=channels)).process_block
        ),
        lambda rate: (
            None if rate in _SUPPORTED else "TruePeakMeter does not support 192000 Hz"
        ),
    )
