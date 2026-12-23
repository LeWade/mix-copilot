"""Core audio data types and metadata enums for DSP interfaces.

Array aliases:

* ``AudioSamples`` is the general audio sample array type.
* ``AudioSignal`` is the input and output type shared by the FFT engine.
* ``MonoSamples`` and ``StereoSamples`` describe one- and two-channel samples.
* ``FrequencyBins`` contains frequency coordinates for spectral data.
* ``MagnitudeSpectrum`` and ``PhaseSpectrum`` contain spectral magnitude and
  phase values, respectively; phase is represented in radians.
* ``ComplexSpectrum`` contains complex64 FFT coefficients, and
  ``WindowSamples`` contains float32 window coefficients.
* ``Spectrum`` groups one-sided FFT coefficients and their typed metadata.
* ``SpectrumAnalysis`` groups the frequency axis, magnitude, phase, and layout
  metadata presented by the spectrum analyzer.
* ``LoudnessAnalysis`` groups scalar sample-peak, true-peak, RMS, and crest
  factor readings for a mono or stereo signal.

All aliases are NumPy ``NDArray`` types. Audio, frequency, magnitude, phase,
and window arrays use ``numpy.float32``; complex FFT coefficients use
``numpy.complex64``. The aliases do not enforce dimensions, channel shape, or
sampling rate. Enums describe metadata categories only. This module does not
load, transform, or analyze audio data.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

AudioSamples = NDArray[np.float32]
MonoSamples = NDArray[np.float32]
StereoSamples = NDArray[np.float32]
FrequencyBins = NDArray[np.float32]
MagnitudeSpectrum = NDArray[np.float32]
PhaseSpectrum = NDArray[np.float32]
WindowSamples = NDArray[np.float32]
ComplexSpectrum = NDArray[np.complex64]
AudioSignal = AudioSamples
FilterCoefficients = NDArray[np.float64]


class AudioFormat(str, Enum):  # noqa: UP042 -- preserve public enum string behavior
    """Sample encoding of an audio stream or file representation.

    Members are ``PCM16`` (signed 16-bit integer PCM), ``PCM24`` (signed
    24-bit integer PCM), ``PCM32`` (signed 32-bit integer PCM), ``FLOAT32``
    (32-bit floating point), and ``FLOAT64`` (64-bit floating point). Values
    describe format categories only and do not implement decoding, encoding,
    or container handling.
    """

    PCM16 = "pcm16"
    PCM24 = "pcm24"
    PCM32 = "pcm32"
    FLOAT32 = "float32"
    FLOAT64 = "float64"


class ChannelLayout(str, Enum):  # noqa: UP042 -- preserve public enum string behavior
    """High-level channel-count category: ``MONO``, ``STEREO``, or
    ``MULTICHANNEL`` for one, two, or more than two channels, respectively.
    """

    MONO = "mono"
    STEREO = "stereo"
    MULTICHANNEL = "multichannel"


class WindowFunction(str, Enum):  # noqa: UP042 -- preserve public enum string behavior
    """Window families available to future spectral interfaces.

    ``HANN``, ``HAMMING``, and ``BLACKMAN`` name their corresponding cosine
    windows. ``RECTANGULAR`` names the unweighted window. This enum does not
    generate or apply window coefficients.
    """

    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    RECTANGULAR = "rectangular"


@dataclass(frozen=True, slots=True)
class Spectrum:
    """One-sided real FFT result and the metadata needed to invert it.

    Coefficients, magnitude, and phase have shape ``(frequency_bins, channels)``.
    Mono signals use one column and stereo signals use two. ``original_shape``
    preserves the input's one-dimensional mono or two-dimensional channel-last
    layout for inverse transformation.
    """

    frequency_bins: FrequencyBins
    coefficients: ComplexSpectrum
    magnitude: MagnitudeSpectrum
    phase: PhaseSpectrum
    sample_rate: int
    window: WindowFunction
    channel_layout: ChannelLayout
    original_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SpectrumAnalysis:
    """Typed magnitude, phase, and frequency-axis analysis result.

    Frequency bins have shape ``(bins,)``. Magnitude and phase have shape
    ``(bins, channels)``; mono has one channel column and stereo has two.
    ``fft_size`` is the number of input frames used by the FFT engine.
    """

    frequency_bins: FrequencyBins
    magnitude: MagnitudeSpectrum
    phase: PhaseSpectrum
    sample_rate: int
    fft_size: int
    channel_layout: ChannelLayout
    window: WindowFunction


@dataclass(frozen=True, slots=True)
class LoudnessAnalysis:
    """Aggregate amplitude metrics calculated over every input channel.

    ``peak`` and ``true_peak`` are absolute sample amplitudes in the input's
    numeric scale. Until oversampling is implemented, ``true_peak`` equals
    ``peak``. ``rms`` uses all samples and channels; ``crest_factor`` is the
    linear ratio ``peak / rms`` or zero for silence.
    """

    peak: float
    true_peak: float
    rms: float
    crest_factor: float
    channel_layout: ChannelLayout


__all__ = [
    "AudioFormat",
    "AudioSignal",
    "AudioSamples",
    "ChannelLayout",
    "ComplexSpectrum",
    "FrequencyBins",
    "FilterCoefficients",
    "LoudnessAnalysis",
    "MagnitudeSpectrum",
    "MonoSamples",
    "PhaseSpectrum",
    "Spectrum",
    "SpectrumAnalysis",
    "StereoSamples",
    "WindowSamples",
    "WindowFunction",
]
