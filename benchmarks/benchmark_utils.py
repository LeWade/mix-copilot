"""Shared signal generation and timing utilities for DSP benchmarks."""

import platform
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

BenchmarkSignal = NDArray[np.float32]
SignalName = str
SignalFactory = Callable[[int, int, int], BenchmarkSignal]

CHANNELS = (1, 2)
SAMPLE_RATES = (44_100, 48_000, 96_000, 192_000)
BLOCK_SIZES = (64, 128, 256, 512, 1024, 2048)
SIGNAL_NAMES = (
    "white_noise",
    "pink_noise",
    "sine_1khz",
    "sine_20hz",
    "sine_20khz",
    "multitone_music",
)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Execution controls; runtime matrix dimensions are fixed by the suite."""

    iterations: int = 3
    warmup_iterations: int = 1
    seed: int = 20260118

    def __post_init__(self) -> None:
        if self.iterations < 2:
            raise ValueError("iterations must be at least 2")
        if self.warmup_iterations < 0:
            raise ValueError("warmup_iterations must be non-negative")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """One processor/matrix timing result or an explicit unsupported case."""

    processor: str
    signal: str
    channels: int
    sample_rate: int
    block_size: int
    average_runtime_ns: float | None
    minimum_runtime_ns: int | None
    maximum_runtime_ns: int | None
    standard_deviation_ns: float | None
    total_runtime_ns: int | None
    processing_time_per_block_ns: float | None
    processing_time_per_sample_ns: float | None
    realtime_factor: float | None
    processed_samples_per_second: float | None
    processing_latency_samples: int
    status: str = "ok"
    note: str = ""

    @classmethod
    def unsupported(
        cls,
        processor: str,
        signal_name: str,
        channels: int,
        sample_rate: int,
        block_size: int,
        note: str,
    ) -> "BenchmarkResult":
        return cls(
            processor,
            signal_name,
            channels,
            sample_rate,
            block_size,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            "unsupported",
            note,
        )


def generate_signal(
    name: SignalName, sample_rate: int, frames: int, channels: int, seed: int
) -> BenchmarkSignal:
    """Generate one deterministic float32 block, identical per fixed inputs."""
    generator = np.random.default_rng(seed)
    time_axis = np.arange(frames, dtype=np.float64) / sample_rate
    frequencies = {
        "sine_1khz": (1_000.0,),
        "sine_20hz": (20.0,),
        "sine_20khz": (20_000.0,),
        "multitone_music": (110.0, 220.0, 440.0, 880.0, 1760.0, 3520.0),
    }
    if name == "white_noise":
        mono = generator.normal(0.0, 0.15, frames)
    elif name == "pink_noise":
        white = generator.normal(0.0, 1.0, frames)
        spectrum = np.fft.rfft(white)
        bins = np.fft.rfftfreq(frames)
        if bins.size > 1:
            spectrum[1:] /= np.sqrt(bins[1:])
        pink = np.asarray(np.fft.irfft(spectrum, n=frames), dtype=np.float64)
        peak = float(np.max(np.abs(pink)))
        mono = pink * (0.15 / peak) if peak > 0 else pink
    elif name in frequencies:
        tones = frequencies[name]
        mono = np.zeros(frames, dtype=np.float64)
        for index, frequency in enumerate(tones):
            mono += (0.3 / len(tones)) * np.sin(
                2.0 * np.pi * frequency * time_axis + index * 0.13
            )
    else:
        raise ValueError(f"unknown benchmark signal {name!r}")
    if channels == 1:
        result = np.asarray(mono, dtype=np.float32)
    elif channels == 2:
        result = np.column_stack((mono, mono * 0.83)).astype(np.float32)
    else:
        raise ValueError("benchmark channel count must be one or two")
    return result


def run_case(
    processor: str,
    signal_name: str,
    sample_rate: int,
    samples: BenchmarkSignal,
    iterations: int,
    warmup_iterations: int,
    operation_factory: Callable[[], Callable[[BenchmarkSignal], object]],
    processing_latency_samples: int = 0,
) -> BenchmarkResult:
    """Time repeated independent blocks; object construction is excluded."""
    for _ in range(warmup_iterations):
        operation_factory()(samples)
    elapsed: list[int] = []
    for _ in range(iterations):
        operation = operation_factory()
        started = perf_counter_ns()
        operation(samples)
        elapsed.append(perf_counter_ns() - started)
    average = float(np.mean(elapsed))
    deviation = float(np.std(elapsed, ddof=1)) if len(elapsed) > 1 else 0.0
    scalar_samples = int(samples.size)
    duration_ns = samples.shape[0] * 1_000_000_000.0 / sample_rate
    return BenchmarkResult(
        processor=processor,
        signal=signal_name,
        channels=1 if samples.ndim == 1 else samples.shape[1],
        sample_rate=sample_rate,
        block_size=samples.shape[0],
        average_runtime_ns=average,
        minimum_runtime_ns=min(elapsed),
        maximum_runtime_ns=max(elapsed),
        standard_deviation_ns=deviation,
        total_runtime_ns=sum(elapsed),
        processing_time_per_block_ns=average,
        processing_time_per_sample_ns=average / scalar_samples,
        realtime_factor=duration_ns / average,
        processed_samples_per_second=scalar_samples * 1_000_000_000.0 / average,
        processing_latency_samples=processing_latency_samples,
    )


def matrix_results(
    processor: str,
    config: BenchmarkConfig,
    operation_factory: Callable[[int, int], Callable[[BenchmarkSignal], object]],
    unsupported: Callable[[int], str | None] | None = None,
    latency_samples: Callable[[int], int] | None = None,
) -> list[BenchmarkResult]:
    """Run one processor over all channel/rate/block dimensions."""
    results: list[BenchmarkResult] = []
    signal_index = 0
    for channels in CHANNELS:
        for sample_rate in SAMPLE_RATES:
            for block_size in BLOCK_SIZES:
                signal_name = SIGNAL_NAMES[signal_index % len(SIGNAL_NAMES)]
                signal_index += 1
                reason = unsupported(sample_rate) if unsupported is not None else None
                if reason is not None:
                    results.append(
                        BenchmarkResult.unsupported(
                            processor,
                            signal_name,
                            channels,
                            sample_rate,
                            block_size,
                            reason,
                        )
                    )
                    continue
                samples = generate_signal(
                    signal_name,
                    sample_rate,
                    block_size,
                    channels,
                    config.seed + channels * 101 + sample_rate + block_size,
                )

                def setup(
                    rate: int = sample_rate, count: int = channels
                ) -> Callable[[BenchmarkSignal], object]:
                    return operation_factory(rate, count)

                results.append(
                    run_case(
                        processor,
                        signal_name,
                        sample_rate,
                        samples,
                        config.iterations,
                        config.warmup_iterations,
                        setup,
                        latency_samples(sample_rate)
                        if latency_samples is not None
                        else 0,
                    )
                )
    return results


def platform_metadata() -> dict[str, str]:
    """Return reproducibility metadata for a report header."""
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }


def result_dict(result: BenchmarkResult) -> dict[str, object]:
    """Convert typed result to a JSON/CSV-friendly dictionary."""
    return asdict(result)
