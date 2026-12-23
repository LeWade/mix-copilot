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
from .loudness import LoudnessAnalyzer
from .spectrum_analyzer import SpectrumAnalyzer
from .types import (
    AudioFormat,
    AudioSamples,
    AudioSignal,
    ChannelLayout,
    ComplexSpectrum,
    FrequencyBins,
    LoudnessAnalysis,
    MagnitudeSpectrum,
    MonoSamples,
    PhaseSpectrum,
    Spectrum,
    SpectrumAnalysis,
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
    "LoudnessAnalysis",
    "LoudnessAnalyzer",
    "MagnitudeSpectrum",
    "Metadata",
    "MonoSamples",
    "PhaseSpectrum",
    "Spectrum",
    "SpectrumAnalysis",
    "SpectrumAnalyzer",
    "StereoSamples",
    "UnsupportedFormatError",
    "WindowSamples",
    "WindowFunction",
    "create_window",
]
