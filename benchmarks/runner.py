"""Automatic benchmark discovery, execution, summary, and report export."""

import argparse
import csv
import importlib
import json
import pkgutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import cast

from .benchmark_utils import (
    BenchmarkConfig,
    BenchmarkResult,
    platform_metadata,
    result_dict,
)


def discover_benchmarks() -> list[ModuleType]:
    """Import all benchmark modules in deterministic module-name order."""
    package = importlib.import_module("benchmarks")
    module_names = sorted(
        info.name
        for info in pkgutil.iter_modules(package.__path__)
        if info.name.startswith("benchmark_") and info.name != "benchmark_utils"
    )
    return [importlib.import_module(f"benchmarks.{name}") for name in module_names]


def run_all(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Execute every discovered processor benchmark sequentially."""
    results: list[BenchmarkResult] = []
    for module in discover_benchmarks():
        candidate = getattr(module, "run", None)
        if not callable(candidate):
            raise TypeError(f"benchmark module {module.__name__} has no run(config)")
        run = cast(Callable[[BenchmarkConfig], list[BenchmarkResult]], candidate)
        module_results = run(config)
        if not isinstance(module_results, list) or not all(
            isinstance(result, BenchmarkResult) for result in module_results
        ):
            raise TypeError(f"benchmark module {module.__name__} returned invalid rows")
        results.extend(module_results)
    return results


def write_reports(
    results: Sequence[BenchmarkResult],
    config: BenchmarkConfig,
    results_directory: Path,
) -> tuple[Path, Path, Path]:
    """Export JSON, CSV, and Markdown files with timestamp/platform metadata."""
    results_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC)
    stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
    platform_info = platform_metadata()
    metadata = {
        "timestamp_utc": timestamp.isoformat(),
        "platform": platform_info,
        "config": {
            "iterations": config.iterations,
            "warmup_iterations": config.warmup_iterations,
            "seed": config.seed,
        },
    }
    rows = [result_dict(result) for result in results]
    json_path = results_directory / f"benchmark-{stamp}.json"
    csv_path = results_directory / f"benchmark-{stamp}.csv"
    markdown_path = results_directory / f"benchmark-{stamp}.md"
    json_path.write_text(
        json.dumps({**metadata, "results": rows}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result_fieldnames = (
        list(rows[0]) if rows else list(BenchmarkResult.__dataclass_fields__)
    )
    fieldnames = ["timestamp_utc", "platform", "python", "seed", *result_fieldnames]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {
                "timestamp_utc": metadata["timestamp_utc"],
                "platform": platform_info["platform"],
                "python": platform_info["python"],
                "seed": config.seed,
                **row,
            }
            for row in rows
        )
    markdown_lines = [
        "# DSP Benchmark Results",
        "",
        f"- Timestamp (UTC): {metadata['timestamp_utc']}",
        f"- Platform: {platform_info['platform']}",
        f"- Python: {platform_info['python']}",
        f"- Iterations: {config.iterations} (warmups: {config.warmup_iterations})",
        f"- Seed: {config.seed}",
        "",
        "| "
        + " | ".join(
            [
                "Processor",
                "Signal",
                "Ch",
                "Rate",
                "Frames",
                "Avg ms",
                "Min ms",
                "Max ms",
                "Std ms",
                "Total ms",
                "Block ms",
                "ns/sample",
                "RT x",
                "Samples/s",
                "Latency samples",
                "Status",
                "Note",
            ]
        )
        + " |",
        "| " + " | ".join(["---"] * 17) + " |",
    ]
    for result in results:
        row = (
            "| {processor} | {signal} | {channels} | {sample_rate} | {block_size} | "
            "{average_runtime_ns} | {minimum_runtime_ns} | {maximum_runtime_ns} | "
            "{standard_deviation_ns} | {total_runtime_ns} | "
            "{processing_time_per_block_ns} | {processing_time_per_sample_ns} | "
            "{realtime_factor} | "
            "{processed_samples_per_second} | {processing_latency_samples} | "
            "{status} | {note} |"
        ).format(
            processor=result.processor,
            signal=result.signal,
            channels=result.channels,
            sample_rate=result.sample_rate,
            block_size=result.block_size,
            average_runtime_ns=_format_metric(result.average_runtime_ns, 1_000_000),
            minimum_runtime_ns=_format_metric(result.minimum_runtime_ns, 1_000_000),
            maximum_runtime_ns=_format_metric(result.maximum_runtime_ns, 1_000_000),
            standard_deviation_ns=_format_metric(
                result.standard_deviation_ns, 1_000_000
            ),
            total_runtime_ns=_format_metric(result.total_runtime_ns, 1_000_000),
            processing_time_per_block_ns=_format_metric(
                result.processing_time_per_block_ns, 1_000_000
            ),
            processing_time_per_sample_ns=_format_metric(
                result.processing_time_per_sample_ns, 1.0
            ),
            realtime_factor=_format_metric(result.realtime_factor, 1.0),
            processed_samples_per_second=_format_metric(
                result.processed_samples_per_second, 1.0
            ),
            processing_latency_samples=result.processing_latency_samples,
            status=result.status,
            note=result.note.replace("|", "\\|"),
        )
        markdown_lines.append(row)
    markdown_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    return json_path, csv_path, markdown_path


def print_summary(results: Sequence[BenchmarkResult]) -> None:
    """Print per-processor timing averages and unsupported-case counts."""
    processors = sorted({result.processor for result in results})
    print(
        f"{'Processor':<24} {'Cases':>7} {'Unsupported':>12} "
        f"{'Mean ms':>12} {'Total ms':>12} {'RT x':>10} {'Latency':>9}"
    )
    print("-" * 98)
    for processor in processors:
        rows = [result for result in results if result.processor == processor]
        measured = [result for result in rows if result.average_runtime_ns is not None]
        unsupported_count = len(rows) - len(measured)
        if measured:
            mean_runtime = sum(
                result.average_runtime_ns or 0.0 for result in measured
            ) / len(measured)
            mean_realtime = sum(
                result.realtime_factor or 0.0 for result in measured
            ) / len(measured)
            mean_text = f"{mean_runtime / 1_000_000:.3f}"
            realtime_text = f"{mean_realtime:.2f}"
            total_text = (
                f"{sum(row.total_runtime_ns or 0 for row in measured) / 1_000_000:.2f}"
            )
            latency_text = str(max(row.processing_latency_samples for row in measured))
        else:
            mean_text = "n/a"
            realtime_text = "n/a"
            total_text = "n/a"
            latency_text = "n/a"
        print(
            f"{processor:<24} {len(rows):>7} {unsupported_count:>12} "
            f"{mean_text:>12} {total_text:>12} {realtime_text:>10} "
            f"{latency_text:>9}"
        )


def _format_metric(value: float | int | None, divisor: float) -> str:
    return "n/a" if value is None else f"{value / divisor:.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m benchmarks``."""
    parser = argparse.ArgumentParser(description="Run deterministic DSP benchmarks")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260118)
    parser.add_argument(
        "--results-dir", type=Path, default=Path(__file__).parent / "results"
    )
    arguments = parser.parse_args(argv)
    config = BenchmarkConfig(
        iterations=arguments.iterations,
        warmup_iterations=arguments.warmups,
        seed=arguments.seed,
    )
    results = run_all(config)
    print_summary(results)
    reports = write_reports(results, config, arguments.results_dir)
    print("\nReports:")
    for report in reports:
        print(f"- {report}")
    return 0


__all__ = ["discover_benchmarks", "main", "run_all", "write_reports"]
