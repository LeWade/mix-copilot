"""Public types for Mix Copilot's DSP package."""

from .audio_loader import (
    AudioFile,
    AudioLoader,
    AudioLoaderError,
    EmptyAudioError,
    FileNotFoundAudioError,
    Metadata,
    UnsupportedFormatError,
)
from .fft import FFTEngine, create_window
from .types import (
    AudioFormat,
    AudioSamples,
    AudioSignal,
    ChannelLayout,
    ComplexSpectrum,
    FrequencyBins,
    MagnitudeSpectrum,
    MonoSamples,
    PhaseSpectrum,
    Spectrum,
    StereoSamples,
    WindowFunction,
    WindowSamples,
)

__all__ = [
    "AudioFile",
    "AudioFormat",
    "AudioSignal",
    "AudioLoader",
    "AudioLoaderError",
    "AudioSamples",
    "ChannelLayout",
    "ComplexSpectrum",
    "EmptyAudioError",
    "FileNotFoundAudioError",
    "FFTEngine",
    "FrequencyBins",
    "MagnitudeSpectrum",
    "Metadata",
    "MonoSamples",
    "PhaseSpectrum",
    "Spectrum",
    "StereoSamples",
    "UnsupportedFormatError",
    "WindowSamples",
    "WindowFunction",
    "create_window",
]
