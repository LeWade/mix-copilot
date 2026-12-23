"""Tests for the public DSP types and enum values."""

import numpy as np
from numpy.typing import NDArray

from mix_copilot_dsp import (
    AudioFormat,
    AudioSamples,
    ChannelLayout,
    FrequencyBins,
    MagnitudeSpectrum,
    MonoSamples,
    PhaseSpectrum,
    StereoSamples,
    WindowFunction,
)


def test_public_array_aliases_use_float32_ndarrays() -> None:
    """Every public array alias resolves to a float32 NumPy NDArray."""
    expected_type = NDArray[np.float32]

    assert AudioSamples == expected_type
    assert MonoSamples == expected_type
    assert StereoSamples == expected_type
    assert FrequencyBins == expected_type
    assert MagnitudeSpectrum == expected_type
    assert PhaseSpectrum == expected_type


def test_audio_format_values() -> None:
    """Audio formats expose stable serialized string values."""
    assert [member.value for member in AudioFormat] == [
        "pcm16",
        "pcm24",
        "pcm32",
        "float32",
        "float64",
    ]


def test_channel_layout_values() -> None:
    """Channel layouts expose mono, stereo, and multichannel categories."""
    assert [member.value for member in ChannelLayout] == [
        "mono",
        "stereo",
        "multichannel",
    ]


def test_window_function_values() -> None:
    """Window function enum exposes the specified window families."""
    assert [member.value for member in WindowFunction] == [
        "hann",
        "hamming",
        "blackman",
        "rectangular",
    ]
