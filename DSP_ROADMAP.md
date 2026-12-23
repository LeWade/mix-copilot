# DSP Roadmap

Status: Draft. Completed work below describes the current implementation; planned work is not implemented.

## Completed

- [x] DSP-001 Core Audio Types — typed float32 sample and spectrum aliases, audio metadata enums, and typed spectrum result structures.
- [x] DSP-002 Audio Loader — SoundFile-based WAV loading to float32 with source metadata and validation errors.
- [x] DSP-003 FFT Engine — NumPy real FFT/IFFT for mono and stereo, with Hann, Hamming, Blackman, and rectangular windows.
- [x] DSP-004 Spectrum Analyzer — frequency bins, magnitude, and phase delegated to the FFT engine.
- [x] DSP-005 Loudness Analyzer — sample peak, provisional true peak, RMS, and linear crest factor.
- [x] DSP-006 Digital Filters — Butterworth low-pass, high-pass, and band-pass design and application through `scipy.signal`.
- [x] DSP-007 LUFS Meter — BS.1770 K-weighted integrated, short-term, and momentary loudness for mono and stereo at common sample rates.
- [x] DSP-008 IIR Processing Engine — stateful causal SOS filtering for offline and streaming mono/stereo blocks.
- [x] DSP-009 Parametric EQ Engine — typed multi-band bell, shelf, pass, notch, and all-pass EQ composed from filter design and processing.
- [x] DSP-010 Compressor — stateful float32 mono/stereo dynamics with linked/dual-mono detection, knee, lookahead, mix, makeup, and bypass.
- [x] DSP-011 Limiter — stateful sample-peak brickwall limiting with ceiling protection, lookahead, and linked/dual-mono modes.
- [x] DSP-012 Spectrum Analyzer — dtype-preserving offline and overlapping streaming FFT analysis with optional exponential magnitude averaging.
- [x] DSP-013 True Peak Meter — BS.1770 Annex 2 polyphase FIR oversampling with sample and inter-sample peak reporting for mono/stereo streams.
- [x] DSP-014 Loudness Normalizer — target-LUFS gain staging with true-peak ceiling enforcement, optional limiter use, and offline/streaming operation.
- [x] DSP-015 Oversampling Engine — stateful polyphase FIR interpolation and decimation with mono/stereo float32/float64 support.
- [x] DSP-016 Master Bus Pipeline — ordered composition of input/output gain, EQ, compressor, limiter, loudness normalization, and analysis stages.
- [x] DSP-017 End-to-End Validation — deterministic integration and regression coverage for program material, complete master chains, streaming, and numerical safety.
- [x] DSP-018 Performance Benchmark Suite — standalone deterministic processor matrix with platform-stamped Markdown, CSV, and JSON reports.

## Proposed next work

1. Decide and implement consistent multichannel support. The current loader can read channel counts beyond two, while FFT, spectrum analysis, loudness, filters, and LUFS accept mono or stereo.
2. Define resampling and channel-conversion requirements before adding those operations.
3. Establish reference audio fixtures, accuracy tolerances, performance budgets, and cross-platform validation for DSP outputs.

## Current boundaries

- The loader supports WAV containers and the PCM or floating-point subtypes documented in `docs/DSP_SPEC.md`.
- FFT and spectrum arrays use one-sided real transforms; magnitude values are currently unnormalized.
- `FilterDesigner.apply` is zero-phase offline filtering; `FilterProcessor` is causal and preserves state across streaming blocks.
- `ParametricEQ` cascades stateful IIR processors for enabled bands and preserves state across blocks.
- Non-rectangular FFT windows are lossy; IFFT returns the windowed signal.
- Loudness metrics aggregate all samples across channels. `LoudnessAnalyzer` retains its provisional sample-peak value; `TruePeakMeter` separately performs BS.1770 oversampling.
- Loudness Range, resampling, and processing layouts beyond mono and stereo are not implemented.
- Limiter ceiling protection is sample-peak only; oversampled inter-sample peak protection is not connected to the limiter.
