# DSP Specification

Status: Draft

## Purpose and scope

This specification records the implemented DSP surface and its current limitations. It does not claim that unimplemented behavior is available.

## Supported inputs and outputs

`AudioLoader` accepts WAV containers with PCM_U8, PCM_16, PCM_24, PCM_32, FLOAT, and DOUBLE subtypes. It returns float32 samples in `(frames, channels)` order and source sample rate, channel count, duration, and bit depth. Processing APIs accept float32 mono as `(frames,)` or `(frames, 1)`, and stereo as `(frames, 2)`. Processing output preserves input shape and float32 dtype.

## Processing requirements

### Core types and FFT

`types.py` provides NumPy sample and spectrum aliases, `AudioFormat`, `ChannelLayout`, `WindowFunction`, and typed `Spectrum` and `SpectrumAnalysis` results. `FFTEngine` uses NumPy real FFT/IFFT and supports arbitrary positive input frame counts. A transform of `n` frames produces `n // 2 + 1` one-sided bins. Hann, Hamming, Blackman, and rectangular windows are supported. Rectangular-window FFT/IFFT round trips restore the input within float32 precision; non-rectangular windows return windowed audio after IFFT.

### Spectrum analysis

`SpectrumAnalyzer` delegates transforms to `FFTEngine`. `analyze` returns frequency bins, raw unnormalized magnitude, phase in radians, sample rate, FFT size, window, and channel layout. `analyze_magnitude` and `analyze_phase` return the respective float32 arrays. Stereo channels are analyzed independently.

`dsp.spectrum.SpectrumAnalyzer` provides the DSP-012 offline and streaming analyzer; the package root exports it as `StreamingSpectrumAnalyzer` while retaining the original root `SpectrumAnalyzer` API. `SpectrumSettings` validates a power-of-two `fft_size` from 256 through 65536, `1 <= hop_size <= fft_size`, and a positive integer sample rate. The analyzer accepts float32 or float64 mono/stereo frames. `analyze` processes exactly one FFT frame. `process` accepts arbitrary blocks, preserves incomplete samples between calls, and emits frames every `hop_size` samples; overlap is `fft_size - hop_size`.

`WindowType` selects Hann, Hamming, Blackman, or rectangular coefficients. `SpectrumFrame` contains frequencies, coherent-gain-normalized one-sided linear magnitudes, magnitudes in dB with a -240 dB floor, phase in radians, and one peak-bin index per channel. Output arrays preserve input float precision. `AveragingMode.EXPONENTIAL` applies `average = smoothing_factor * current + (1 - smoothing_factor) * previous` to linear magnitude before dB conversion; `NONE` returns each frame's magnitude directly. `reset()` clears pending overlap, channel/dtype lock, and average state.

### Loudness

`LoudnessAnalyzer` returns aggregate peak, true peak, RMS, linear crest factor, and channel layout. Metrics aggregate all samples across all input channels. Silence returns zero crest factor. True Peak currently equals sample peak; oversampling has not been implemented.

`LUFSAnalyzer.analyze(samples, sample_rate)` returns a typed `LUFSAnalysis` with integrated, short-term, and momentary LUFS plus sample rate and channel layout. It applies the BS.1770 K-weighting biquads and supports 44.1, 48, 88.2, and 96 kHz. Momentary uses a 400 ms window, short-term uses 3 seconds, and integrated loudness uses 400 ms blocks with 75% overlap, a -70 LUFS absolute gate, and a -10 LU relative gate. Inputs shorter than a momentary or short-term window use all available frames for that reading. Silence or a measurement with no blocks above the absolute gate returns negative infinity. LRA and multichannel input are not supported.

### True-peak metering

`TruePeakSettings(sample_rate, oversampling_factor=4, channels=1)` accepts sample rates of 44.1, 48, 88.2, or 96 kHz, oversampling factors 4 or 8, and one or two channels. `TruePeakMeter.process(samples)` resets and analyzes a complete signal including the FIR tail. `process_block(samples)` processes consecutive blocks and returns cumulative stream readings while retaining interpolation history; call `reset()` to clear state. Input accepts float32 or float64 mono `(frames,)` and configured mono/stereo `(frames, channels)` data; input dtype and channel count must remain consistent within a stream. `TruePeakAnalysis` reports linear sample and true peak values and their dBFS equivalents. Silence reports negative infinity in dBFS. The 4x interpolation path uses the order-48, four-phase FIR coefficients specified in ITU-R BS.1770 Annex 2; 8x uses a windowed-sinc polyphase FIR. This meter is independent of the legacy `LoudnessAnalyzer.true_peak` field and is not yet wired into limiter protection.

### Loudness normalization

`LoudnessNormalizer(sample_rate, settings)` accepts `LoudnessNormalizerSettings` with `target_lufs`, `true_peak_ceiling`, `dual_pass`, `use_limiter`, `max_gain_db`, and `min_gain_db`. `normalize(samples)` performs offline analysis and processing; `process_block(samples)` returns immediately normalized blocks and retains true-peak and limiter state. The LUFS analyzer currently accepts float32, so float64 input is converted for measurement; normalized output is converted back to the original input dtype. Results include normalized `samples`, input `measured_lufs`, applied gain, input/output linear true peak, and whether limiting was used. Positive/negative gain is clamped to the configured range. When a requested gain would put true peak above the configured ceiling, the existing limiter runs if enabled; a final true-peak check applies gain reduction as needed. With limiter disabled, gain is clamped to the ceiling directly. Silence is unchanged and reports negative-infinity LUFS/dBTP. Streaming measurements are per input block rather than cumulative programme loudness.

### Oversampling

`OversamplingEngine(OversamplingSettings(factor, filter_length=65, minimum_phase=False, compensate_latency=True))` accepts factors `OversamplingFactor.X1`, `X2`, `X4`, and `X8`. It accepts non-empty mono `(frames,)` or channel-last one/two-channel float32 or float64 audio. `process(samples)` resets stream state and returns an `OversamplingResult`; `process_block(samples)` retains interpolation and decimation FIR delay lines and locks dtype/channel count until `reset()`. Results include the decimated original-rate `samples`, `oversampled_samples` at `factor * sample_rate`, `effective_factor`, `latency_samples`, and `processing_delay`. The anti-imaging interpolator and anti-aliasing decimator use a Kaiser-windowed FIR prototype. Linear phase is the default; `minimum_phase=True` converts the prototype. Offline latency compensation aligns the decimated output and zero-pads its tail. Streaming blocks retain the causal processing delay and report it in the result. Factor 1 is exact passthrough.

### Master bus pipeline

`MasterPipelineSettings(sample_rate, ...)` controls input gain, `ParametricEQ`, `Compressor`, `Limiter`, `LoudnessNormalizer`, output gain, analysis, and whole-pipeline bypass. Processor options are supplied as `ParametricEQSettings`, `CompressorSettings`, `LimiterSettings`, and `LoudnessNormalizerSettings`. Processing order is input gain, EQ, compressor, limiter, loudness normalizer, output gain, then analysis. All processing stages are disabled by default; analysis is enabled by default. `MasterPipeline.process(samples)` resets state and processes an offline signal. `process_block(samples)` retains processor state and locks input dtype/channel count until `reset()`. Runtime controls are `set_stage_enabled(stage, enabled)` and `set_bypass(bypass)`. Float32/float64 mono/stereo shape and dtype are preserved; float64 values pass through existing float32-only processors by converting at stage boundaries. `MasterPipelineResult` contains output samples and optional `MasterPipelineAnalysis`. Analysis reports integrated, short-term, and momentary LUFS; LRA is `None` because it is not available; sample peak, true peak, maximum compressor/limiter gain reduction, spectrum, and lookahead latency in samples. Processing latency reports compressor and limiter lookahead only. Existing modules' lookahead and streaming tail behavior apply.

### End-to-end validation

The E2E suite validates integration without introducing DSP algorithms. Scenarios include empty and configured master chains, all individual stages, oversampling before the master bus, offline and streaming operation, reset determinism, mono/stereo and float32/float64, long signals, white and pink noise, sine sweeps, silence, impulses, already-mastered material, high crest-factor signals, and loud/quiet inputs. It checks finite output audio, shape/channel/dtype preservation, deterministic block/offline behavior, sample-peak limiter ceiling, true-peak normalizer ceiling, LUFS target tolerance, and oversampling latency metadata. LUFS analysis may report negative infinity for silence or signals below its absolute gate; this is expected measurement behavior and not a non-finite audio output.

### Filters

`FilterDesigner` designs Butterworth LowPass, HighPass, and BandPass filters and parametric biquad responses from `FilterSpec`. Parametric filter types include bell, low/high shelf, EQ low/high pass, notch, and all-pass, with `gain_db` and `q` parameters. Coefficients use second-order sections. Frequencies must be strictly between zero and Nyquist; band-pass cutoffs must satisfy `low < high`. `FilterDesigner.apply` uses zero-phase `scipy.signal.sosfiltfilt`, keeps channels independent, and preserves shape and float32 dtype. Inputs shorter than SciPy's padding requirement raise `FilterApplicationError`.

`FilterProcessor` accepts float64 SOS coefficients returned by `FilterDesigner.design` and applies causal filtering with SciPy's stateful SOS routine. `process(samples)` retains delay state between consecutive float32 mono/stereo blocks; concatenated block output matches one call over the full signal. `process_offline(samples)` resets to zero state before filtering the complete signal, and `reset()` clears delay state. Channel count must stay fixed until reset. Coefficients must be finite, have shape `(sections, 6)`, have non-zero `a0`, and have all section poles strictly inside the unit circle. Invalid coefficients raise `InvalidFilterCoefficientsError`; changing channel count raises `FilterStateError`.

`ParametricEQ(sample_rate, bands)` accepts an ordered sequence of `EQBand(type, frequency, gain_db, q, enabled)` definitions. It builds `FilterSpec` values and composes `FilterDesigner.design` with stateful `FilterProcessor` instances for each enabled band. `EQBandType` supports Bell, LowShelf, HighShelf, LowPass, HighPass, Notch, and AllPass. `process(samples)` cascades active bands, preserves mono/stereo layout, shape, and float32 dtype, and retains each band's state across calls. Disabled bands are omitted; zero enabled bands bypass with an unchanged copy. `reset()` clears all band state.

### Dynamics processing

`Compressor(sample_rate, settings)` accepts `CompressorSettings` and processes float32 mono/stereo blocks with persistent detector and lookahead state. Settings include threshold, ratio, attack/release seconds, makeup gain, dry/wet mix, hard/soft knee and knee width, peak/RMS detector, stereo-linked/dual-mono mode, optional lookahead seconds, and bypass. `process(samples)` returns same-shape float32 output; `process_with_analysis(samples)` additionally returns `CompressorAnalysis` for the block. `reset()` clears envelope and delay state. Bypass is sample-transparent. The processor does not hard-clip output; float32 values may exceed unity to retain headroom. It allocates one output block per call and uses no temporary arrays in its per-sample loop.

`Limiter(sample_rate, settings)` accepts `LimiterSettings` with `ceiling_dbfs`, `threshold_db`, release, optional attack, lookahead, stereo-linked/dual-mono selection, and bypass. `process(samples)` returns stateful same-shape float32 mono/stereo output; `process_with_analysis(samples)` returns block gain-reduction readings in `LimiterAnalysis`; `reset()` clears detector and delay state. Input samples must be finite. The final gain guard ensures output sample peak never exceeds the configured ceiling. This is sample-peak protection, not true-peak/ISP protection; oversampled detection is reserved for a future extension. Bypass disables limiter envelope dynamics but keeps the ceiling guard active. The limiter allocates one output array per block and creates no temporary arrays in its per-frame loop.

## Quality and performance

Unit tests cover WAV input cases, FFT/IFFT, windows, spectral peaks and dimensions, loudness metrics, silence, Butterworth and parametric filter responses, IIR impulse response, streaming block equivalence, state continuity, mono/stereo parity, EQ bypass/cascade/reset/determinism, compressor detector/knee/link/lookahead/bypass and block behavior, and limiter ceiling guarantees, linking, lookahead, bypass, reset, determinism, and analysis. Reference quality targets, performance budgets, and large-file memory requirements remain to be specified.

## Errors and edge cases

The WAV loader raises typed errors for missing files, unsupported formats/subtypes, empty audio, and loading failures. Filters raise `InvalidFilterSpecError` for invalid design parameters and `FilterApplicationError` when zero-phase filtering cannot be applied. FFT, analyzer, and loudness APIs reject non-float32 inputs and unsupported shapes. Clipping policy and behavior for non-finite samples remain unspecified.

## Validation strategy

The current pytest suite uses synthetic WAV fixtures and deterministic signal tests. Future validation should add reference audio, accuracy tolerances, listening tests where relevant, and regression checks across supported platforms.

## Interfaces and data contracts

The public package surface is exported by `packages/dsp/__init__.py`. Current public types, classes, functions, and exceptions include the names in its `__all__`. See `DSP_ARCHITECTURE.md` for module relationships. Compatibility/versioning guarantees have not yet been defined.

## Open questions

LRA, multichannel processing, resampling, magnitude normalization, and cross-platform performance remain open work. The separate oversampled true-peak meter is implemented; the legacy aggregate loudness result and limiter have not been migrated to use it.
