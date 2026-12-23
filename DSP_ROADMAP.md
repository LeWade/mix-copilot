# DSP Roadmap

Status: Draft. Completed work below describes the current implementation; planned work is not implemented.

## Completed

- [x] DSP-001 Core Audio Types — typed float32 sample and spectrum aliases, audio metadata enums, and typed spectrum result structures.
- [x] DSP-002 Audio Loader — SoundFile-based WAV loading to float32 with source metadata and validation errors.
- [x] DSP-003 FFT Engine — NumPy real FFT/IFFT for mono and stereo, with Hann, Hamming, Blackman, and rectangular windows.
- [x] DSP-004 Spectrum Analyzer — frequency bins, magnitude, and phase delegated to the FFT engine.
- [x] DSP-005 Loudness Analyzer — sample peak, provisional true peak, RMS, and linear crest factor.
- [x] DSP-006 Digital Filters — Butterworth low-pass, high-pass, and band-pass design and application through `scipy.signal`.

## Proposed next work

1. Implement oversampling-based true-peak measurement; the current value is the sample peak.
2. Specify and implement LUFS metering, including weighting, channel handling, gating, and validation against a chosen standard.
3. Decide and implement consistent multichannel support. The current loader can read channel counts beyond two, while FFT, spectrum analysis, loudness, and filters accept mono or stereo.
4. Define resampling and channel-conversion requirements before adding those operations.
5. Establish reference audio fixtures, accuracy tolerances, performance budgets, and cross-platform validation for DSP outputs.

## Current boundaries

- The loader supports WAV containers and the PCM or floating-point subtypes documented in `docs/DSP_SPEC.md`.
- FFT and spectrum arrays use one-sided real transforms; magnitude values are currently unnormalized.
- Non-rectangular FFT windows are lossy; IFFT returns the windowed signal.
- Loudness metrics aggregate all samples across channels. True Peak is not oversampled.
- LUFS, resampling, and processing layouts beyond mono and stereo are not implemented.
