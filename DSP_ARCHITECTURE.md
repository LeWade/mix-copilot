# DSP Architecture

Status: Draft. This document describes the current implementation in `packages/dsp/`.

## Package structure

- `types.py` — public NumPy array aliases, format/layout/window enums, and typed result dataclasses.
- `audio_loader.py` — WAV decoding through SoundFile and source metadata.
- `fft.py` — window creation and one-sided real FFT/IFFT through NumPy.
- `spectrum_analyzer.py` — spectrum result facade over `FFTEngine`.
- `spectrum.py` — dtype-preserving offline and streaming FFT spectrum analyzer with overlap and averaging.
- `true_peak.py` — sample and oversampled true-peak metering with polyphase FIR state across blocks.
- `loudness_normalizer.py` — LUFS target gain staging with true-peak ceiling checks, optional limiting, and dtype-preserving offline/block APIs.
- `oversampling.py` — stateful polyphase FIR interpolation/decimation with latency reporting and offline compensation.
- `master_pipeline.py` — ordered master-bus composition of existing gain, EQ, dynamics, loudness, and analysis modules.
- `loudness.py` — aggregate amplitude metrics.
- `filters.py` — Butterworth filter design/application through `scipy.signal`.
- `filter_processor.py` — stateful causal SOS IIR processing for mono/stereo offline calls or consecutive blocks.
- `parametric_eq.py` — typed EQ-band configuration composed from `FilterDesigner` and `FilterProcessor`.
- `compressor.py` — stateful mono/stereo dynamics processing with linked or dual-mono detectors and optional lookahead.
- `limiter.py` — stateful sample-peak ceiling protection with lookahead and stereo linking.
- `__init__.py` — supported package-level public exports.

## Data flow

```text
WAV path
  -> AudioLoader.load
  -> AudioFile(samples: float32 frames x channels, metadata)
  -> FFTEngine.fft -> Spectrum
       -> SpectrumAnalyzer.analyze -> SpectrumAnalysis
       -> FFTEngine.ifft

float32 mono/stereo samples
  -> LoudnessAnalyzer -> LoudnessAnalysis

FilterSpec
  -> FilterDesigner.design -> SciPy Butterworth SOS
  -> FilterDesigner.apply(samples, spec) -> same-shape float32 samples

SciPy SOS coefficients
  -> FilterProcessor
  -> process_offline(samples) or process(consecutive_block) -> same-shape float32 samples

EQBand definitions
  -> ParametricEQ builds FilterSpec per enabled band
  -> FilterDesigner.design -> FilterProcessor cascade -> same-shape float32 samples

CompressorSettings
  -> Compressor(sample_rate, settings)
  -> process(streaming_block) -> float32 block + CompressorAnalysis

LimiterSettings
  -> Limiter(sample_rate, settings)
  -> process(streaming_block) -> ceiling-safe float32 block + LimiterAnalysis

SpectrumSettings
  -> StreamingSpectrumAnalyzer.analyze(exact_fft_frame)
  -> process(streaming_block) -> SpectrumFrame values at hop_size intervals

TruePeakSettings
  -> TruePeakMeter.process(offline signal) or process_block(streaming signal)
  -> BS.1770 polyphase FIR interpolation -> cumulative sample/true-peak analysis

LoudnessNormalizerSettings
  -> LoudnessNormalizer.normalize(offline signal) or process_block
  -> LUFSAnalyzer -> bounded gain -> TruePeakMeter -> optional Limiter -> result

OversamplingSettings
  -> OversamplingEngine.process(offline signal) or process_block
  -> polyphase anti-imaging FIR -> high-rate signal -> anti-alias FIR decimator

MasterPipelineSettings
  -> MasterPipeline.process(offline signal) or process_block
  -> input gain -> ParametricEQ -> Compressor -> Limiter -> LoudnessNormalizer
  -> output gain -> LUFS / peak / spectrum analysis
```

## Contracts and relationships

`AudioSamples`, `MonoSamples`, `StereoSamples`, and spectral aliases are NumPy arrays. Aliases communicate dtype and role but do not encode dimensional shape in the type system. Runtime checks enforce float32 input and mono/stereo channel layouts in processing modules.

`AudioLoader` currently returns samples in `(frames, channels)` order, including mono as one column. FFT, analyzer, loudness, and filters accept one-dimensional mono, `(frames, 1)` mono, and `(frames, 2)` stereo, preserving the input shape where they return samples.

`FFTEngine` owns windowing and Fourier transforms. `SpectrumAnalyzer` calls that engine and selects the frequency, magnitude, and phase fields; it does not duplicate FFT implementation. For `n` input frames, the real transform has `n // 2 + 1` bins. Spectral magnitude is currently raw, unnormalized FFT magnitude.

The newer `spectrum.SpectrumAnalyzer` accepts float32 or float64 frames and performs normalized one-sided FFT magnitude, dB conversion, phase and peak-bin reporting. Its streaming mode retains samples across arbitrary blocks, uses `fft_size - hop_size` overlap, and optionally applies exponential averaging to linear magnitude. The package root preserves the earlier `SpectrumAnalyzer` API and exports the new class as `StreamingSpectrumAnalyzer` to avoid changing existing callers.

The FFT engine uses float32 samples, complex64 coefficients, and float32 frequency, magnitude, and phase arrays. Rectangular-window FFT/IFFT restores the source within float32 precision. Other windows return the windowed signal after IFFT because windowing is lossy.

`LoudnessAnalyzer` computes aggregate sample peak, RMS, and linear crest factor over all samples and channels. Its true-peak field currently equals sample peak; oversampling is not implemented.

`LUFSAnalyzer` applies the BS.1770 K-weighting stages per channel, then calculates 400 ms momentary loudness, 3 s short-term loudness, and integrated loudness using 400 ms blocks with 75% overlap plus absolute and relative gates. It supports mono/stereo at 44.1, 48, 88.2, and 96 kHz. Short input uses its full available duration for momentary/short-term output; gated silence is negative infinity. LRA and multichannel weighting are not implemented.

`TruePeakMeter` reports sample peak and BS.1770 Annex 2 polyphase FIR oversampled peak for mono/stereo at 44.1, 48, 88.2, and 96 kHz. The default 4x path uses the Annex 2 order-48, four-phase coefficients; optional 8x uses a windowed-sinc polyphase interpolator. `process_block` maintains FIR history and cumulative readings, while `process` resets and drains the FIR tail for an offline signal. Both float32 and float64 inputs are accepted; scalar readings retain full Python float precision. The limiter does not yet consume these readings.

`LoudnessNormalizer` measures each complete offline signal or streaming block with `LUFSAnalyzer`, computes gain toward a configured integrated-LUFS target, and checks the requested gain against input true peak using `TruePeakMeter`. Gain is bounded by the configured minimum and maximum. If `use_limiter` is enabled and requested gain would exceed the true-peak ceiling, it invokes `Limiter` and verifies the result with another true-peak measurement; otherwise gain is reduced to stay under the ceiling. `normalize` resets and processes the complete signal. `process_block` retains meter and limiter state between calls, but measures each input block independently. Both APIs preserve mono/stereo channel layout and float32/float64 output dtype. Silence receives unity gain.

`OversamplingEngine` uses a windowed low-pass FIR split into polyphase interpolation branches and a stateful decimation FIR. It returns an original-rate round-trip signal and the interpolated high-rate signal. Factors 1x, 2x, 4x, and 8x are supported. Both FIR delay lines persist between streaming blocks; stream channel count and dtype are locked until reset. Linear-phase FIR is the default, with optional minimum-phase conversion. Offline processing can align the decimated signal by removing the calculated round-trip delay and padding the end. Streaming processing reports, but does not remove, its fixed algorithmic delay.

`MasterPipeline` composes existing processors in a fixed order, with independent runtime stage switches and whole-pipeline bypass. It supports offline reset-and-process calls and stateful block calls. Float64 input is converted to float32 for existing float32-only processors, then converted back to float64 at the stage boundary. Analysis includes LUFS, sample and true peak, gain reduction, and spectrum. LRA is a `None` placeholder because it is not implemented. Reported latency is the sum of enabled compressor and limiter lookahead frames; filter phase delay and normalizer timing are not included.

`FilterDesigner` validates `FilterSpec`, designs Butterworth SOS coefficients with `scipy.signal.butter` or parametric biquad SOS coefficients for EQ responses, then applies `scipy.signal.sosfiltfilt` along axis 0 so stereo channels are filtered independently. Output dtype and shape match the input. Very short inputs may fail the zero-phase padding requirement with `FilterApplicationError`.

`FilterProcessor` accepts the same SOS coefficients from `FilterDesigner.design` and applies causal `scipy.signal.sosfilt`. It retains delay state between calls, so processing consecutive blocks matches one call over the concatenated signal. Mono/stereo channels have independent state. Input channel count cannot change until `reset`; `process_offline` resets before processing a complete signal. The processor validates finite coefficients and rejects sections with poles on or outside the unit circle.

`ParametricEQ` maps bell, shelf, pass, notch, and all-pass `EQBand` models to `FilterSpec`, designs each enabled band's SOS coefficients through `FilterDesigner`, and cascades `FilterProcessor` instances. Each band has independent retained state; disabled bands are omitted, and an empty configuration returns a float32 copy of the input. EQ processing preserves input shape and supports mono/stereo.

`Compressor` maintains attack/release detector envelopes and an optional preallocated lookahead delay ring between blocks. It supports peak or RMS detection, soft or hard knee, stereo-linked or dual-mono gain, makeup gain, dry/wet blend, and bypass. Processing uses scalar per-frame work and one output allocation per block; it does not clamp samples, so float headroom is preserved. `CompressorAnalysis` reports block input/output peak and RMS plus maximum and mean gain reduction.

`Limiter` uses a stateful sample-peak detector, optional attack, release smoothing, and a preallocated lookahead ring. A final gain-based ceiling guard guarantees sample peaks stay at or below `ceiling_dbfs` in linked stereo and dual-mono modes; it does not hard-clip. Bypass disables envelope limiting while retaining the ceiling guard. ISP-safe oversampled detection is not active; the peak detector remains an isolated stage for a future oversampled implementation. Like the compressor, the limiter allocates one output block per call and no temporary arrays in its frame loop.

## Current limitations

- Processing modules support mono and stereo; multichannel processing is not implemented.
- Only WAV file loading is supported. Resampling and channel conversion are not provided.
- Loudness Range (LRA) is not implemented. Streaming normalization is per block; it does not calculate a cumulative programme-integrated LUFS value.

## End-to-end validation

`packages/dsp/tests/test_end_to_end.py` exercises the composed master pipeline with empty and full chains, individual processing stages, streaming and offline calls, mono/stereo and float32/float64 signals, oversampling, representative program material, gain extremes, and deterministic reset behavior. The suite validates output finiteness, shape, dtype, limiter sample ceiling, normalizer true-peak ceiling, LUFS target tolerance, and reported oversampling delay. LRA remains explicitly unavailable and is asserted as a placeholder rather than inferred.

## Benchmark infrastructure

The top-level `benchmarks/` package is a standalone tooling package and does not add benchmark code to `packages/dsp/`. It discovers processor modules, generates fixed-seed signal blocks, runs the mono/stereo, sample-rate, and block-size matrix sequentially, and exports timestamped Markdown/CSV/JSON reports. Timing uses `perf_counter_ns`; unsupported rates in existing processors are represented by explicit skipped rows.
- Magnitude normalization and window-compensated spectral amplitudes are not provided.
