"""Tests for deterministic benchmark generation and report exports."""

import csv
import json
from pathlib import Path

import numpy as np
from benchmarks.benchmark_utils import (
    BenchmarkConfig,
    BenchmarkResult,
    generate_signal,
    run_case,
)
from benchmarks.runner import discover_benchmarks, write_reports


def test_generated_signal_is_repeatable_and_stereo_channel_is_fixed() -> None:
    first = generate_signal("pink_noise", 48_000, 512, 2, seed=77)
    second = generate_signal("pink_noise", 48_000, 512, 2, seed=77)

    assert first.dtype == np.dtype(np.float32)
    assert first.shape == (512, 2)
    assert np.array_equal(first, second)


def test_timing_metrics_use_complete_scalar_sample_count() -> None:
    samples = generate_signal("sine_1khz", 48_000, 128, 2, seed=1)
    result = run_case(
        "noop",
        "sine_1khz",
        48_000,
        samples,
        iterations=2,
        warmup_iterations=0,
        operation_factory=lambda: lambda block: block.copy(),
    )

    assert result.average_runtime_ns is not None
    assert result.minimum_runtime_ns is not None
    assert result.maximum_runtime_ns is not None
    assert result.standard_deviation_ns is not None
    assert result.processing_time_per_block_ns == result.average_runtime_ns
    assert result.processing_time_per_sample_ns == result.average_runtime_ns / 256
    assert result.realtime_factor is not None and result.realtime_factor > 0.0
    assert result.processed_samples_per_second is not None


def test_discovery_finds_all_processor_benchmarks() -> None:
    names = {module.__name__.rsplit(".", 1)[-1] for module in discover_benchmarks()}

    assert names == {
        "benchmark_compressor",
        "benchmark_eq",
        "benchmark_limiter",
        "benchmark_loudness",
        "benchmark_master_pipeline",
        "benchmark_oversampling",
        "benchmark_spectrum",
        "benchmark_true_peak",
    }


def test_reports_export_json_csv_and_markdown(tmp_path: Path) -> None:
    result = BenchmarkResult(
        processor="test",
        signal="sine_1khz",
        channels=1,
        sample_rate=48_000,
        block_size=128,
        average_runtime_ns=1000.0,
        minimum_runtime_ns=900,
        maximum_runtime_ns=1100,
        standard_deviation_ns=141.4,
        total_runtime_ns=2000,
        processing_time_per_block_ns=1000.0,
        processing_time_per_sample_ns=7.8125,
        realtime_factor=2666.0,
        processed_samples_per_second=128_000_000.0,
        processing_latency_samples=0,
    )
    skipped = BenchmarkResult.unsupported(
        "test", "sine_20khz", 1, 192_000, 128, "unsupported rate"
    )
    reports = write_reports(
        (result, skipped), BenchmarkConfig(iterations=2, warmup_iterations=0), tmp_path
    )

    assert len(reports) == 3
    assert all(path.is_file() for path in reports)
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert len(payload["results"]) == 2
    assert payload["results"][1]["status"] == "unsupported"
    assert "Timestamp (UTC)" in reports[2].read_text(encoding="utf-8")
    with reports[1].open(encoding="utf-8", newline="") as csv_file:
        row = next(csv.DictReader(csv_file))
    assert row["timestamp_utc"]
    assert row["platform"]
