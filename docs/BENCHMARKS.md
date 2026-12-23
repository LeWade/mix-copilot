# DSP Benchmarks

Status: Draft.

## Philosophy

Benchmarks live in the standalone top-level `benchmarks/` package, outside
`packages/dsp/`. They measure existing public processors and do not add runtime
DSP algorithms. Timing uses only `time.perf_counter_ns()`. Processor setup is
excluded from timed sections; each measurement processes one block with a
fresh processor instance after configurable warmups.

## Deterministic execution

Signal generation uses NumPy's seeded generator. The default seed is
`20260118`; pass `--seed` to select another stable sequence. Signal families
include white and pink noise, 1 kHz, 20 Hz, and 20 kHz tones, and a multitone
music-like signal. The suite assigns these signals deterministically across
the complete matrix of mono/stereo, 44.1/48/96/192 kHz, and 64/128/256/512/1024/
2048-frame blocks. Each processor sees every signal family across the matrix.

## Running benchmarks

From the repository root, synchronize dependencies and run:

```sh
uv sync --all-groups
uv run python -m benchmarks
```

Options include `--iterations` (at least two; default 3), `--warmups` (default
1), `--seed` (default 20260118), and `--results-dir` (default
`benchmarks/results/`). Modules named `benchmark_*.py` are discovered and run
sequentially. The console summary groups cases per processor and includes case
count, unsupported count, mean block time, total time across measured blocks,
mean realtime factor, and maximum reported processing latency.

## Metrics and interpretation

Each measured case records average, minimum, maximum, and sample standard
deviation runtime; total runtime across timed iterations; processing time per
block and scalar sample; realtime factor; processed scalar samples per second;
and reported processing latency in samples. Realtime factor above 1 means
measured processing completed faster than the corresponding audio duration.
Results are sensitive to CPU load, power state, Python build, and operating
system; avoid comparing runs taken under materially different conditions.

Rates unsupported by the existing LUFS or true-peak APIs are emitted as
`unsupported` rows with a reason, rather than silently benchmarking a different
configuration. The 192 kHz matrix row remains present for every processor.

## Comparing runs

Every run writes timestamped Markdown, CSV, and JSON files to the results
directory. All formats include a UTC timestamp and platform/Python information;
JSON also records implementation, CPU metadata, seed, iteration/warmup counts,
and all per-case metrics. Compare equivalent
processor, signal, channel, sample-rate, and block-size rows. For stable
comparisons, use the same machine, seed, iteration count, warmup count, and
power conditions; focus on trends across repeated runs rather than a single
minimum.

## Reproducibility

The benchmark matrix, signal assignment, and seed are deterministic. Timings
are inherently platform-dependent. Reports record the execution environment
and are intended as evidence for local regression tracking, not universal
performance guarantees. Unsupported configurations are explicitly identified.
