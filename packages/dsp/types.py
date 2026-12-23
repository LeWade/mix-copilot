"""Core audio data types and metadata enums for DSP interfaces.

Array aliases:

* ``AudioSamples`` is the general audio sample array type.
* ``MonoSamples`` and ``StereoSamples`` describe one- and two-channel samples.
* ``FrequencyBins`` contains frequency coordinates for spectral data.
* ``MagnitudeSpectrum`` and ``PhaseSpectrum`` contain spectral magnitude and
  phase values, respectively; phase is represented in radians.

Every alias is a NumPy ``NDArray`` with ``numpy.float32`` elements. These
aliases do not enforce a particular number of dimensions, channel shape, or
sampling rate. The enums describe metadata categories only. This module does
not load, transform, or analyze audio data.
"""

from enum import Enum

import numpy as np
from numpy.typing import NDArray

AudioSamples = NDArray[np.float32]
MonoSamples = NDArray[np.float32]
StereoSamples = NDArray[np.float32]
FrequencyBins = NDArray[np.float32]
MagnitudeSpectrum = NDArray[np.float32]
PhaseSpectrum = NDArray[np.float32]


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


__all__ = [
    "AudioFormat",
    "AudioSamples",
    "ChannelLayout",
    "FrequencyBins",
    "MagnitudeSpectrum",
    "MonoSamples",
    "PhaseSpectrum",
    "StereoSamples",
    "WindowFunction",
]
