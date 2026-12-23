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

### Loudness

`LoudnessAnalyzer` returns aggregate peak, true peak, RMS, linear crest factor, and channel layout. Metrics aggregate all samples across all input channels. Silence returns zero crest factor. True Peak currently equals sample peak; oversampling has not been implemented. LUFS is not implemented.

### Filters

`FilterDesigner` designs Butterworth LowPass, HighPass, and BandPass filters from `FilterSpec` and applies them through `scipy.signal.sosfiltfilt` on the frames axis. Filter coefficients use second-order sections. Cutoffs must be strictly between zero and Nyquist; band-pass cutoffs must satisfy `low < high`. Application is zero-phase, keeps channels independent, and preserves shape and float32 dtype. Inputs shorter than SciPy's padding requirement raise `FilterApplicationError`.

## Quality and performance

Unit tests cover WAV input cases, FFT/IFFT, windows, spectral peaks and dimensions, loudness metrics, silence, filter responses, parameters, and mono/stereo handling. Reference quality targets, performance budgets, and large-file memory requirements remain to be specified.

## Errors and edge cases

The WAV loader raises typed errors for missing files, unsupported formats/subtypes, empty audio, and loading failures. Filters raise `InvalidFilterSpecError` for invalid design parameters and `FilterApplicationError` when zero-phase filtering cannot be applied. FFT, analyzer, and loudness APIs reject non-float32 inputs and unsupported shapes. Clipping policy and behavior for non-finite samples remain unspecified.

## Validation strategy

The current pytest suite uses synthetic WAV fixtures and deterministic signal tests. Future validation should add reference audio, accuracy tolerances, listening tests where relevant, and regression checks across supported platforms.

## Interfaces and data contracts

The public package surface is exported by `packages/dsp/__init__.py`. Current public types, classes, functions, and exceptions include the names in its `__all__`. See `DSP_ARCHITECTURE.md` for module relationships. Compatibility/versioning guarantees have not yet been defined.

## Open questions

True-peak oversampling, LUFS standard and gating, multichannel processing, resampling, magnitude normalization, and cross-platform performance remain open work.
