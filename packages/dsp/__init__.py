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
from .filter_processor import (
    FilterProcessor,
    FilterProcessorError,
    FilterStateError,
    InvalidFilterCoefficientsError,
)
from .filters import (
    FilterApplicationError,
    FilterDesigner,
    FilterError,
    FilterSpec,
    FilterType,
    InvalidFilterSpecError,
)
from .loudness import LoudnessAnalyzer
from .lufs import LUFSAnalysis, LUFSAnalyzer
from .parametric_eq import EQBand, EQBandType, ParametricEQ
from .spectrum_analyzer import SpectrumAnalyzer
from .types import (
    AudioFormat,
    AudioSamples,
    AudioSignal,
    ChannelLayout,
    ComplexSpectrum,
    FilterCoefficients,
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
    "EQBand",
    "EQBandType",
    "FileNotFoundAudioError",
    "FFTEngine",
    "FilterApplicationError",
    "FilterCoefficients",
    "FilterDesigner",
    "FilterError",
    "FilterProcessor",
    "FilterProcessorError",
    "FilterStateError",
    "FilterSpec",
    "FilterType",
    "FrequencyBins",
    "LoudnessAnalysis",
    "LoudnessAnalyzer",
    "LUFSAnalysis",
    "LUFSAnalyzer",
    "InvalidFilterSpecError",
    "InvalidFilterCoefficientsError",
    "MagnitudeSpectrum",
    "Metadata",
    "MonoSamples",
    "PhaseSpectrum",
    "ParametricEQ",
    "Spectrum",
    "SpectrumAnalysis",
    "SpectrumAnalyzer",
    "StereoSamples",
    "UnsupportedFormatError",
    "WindowSamples",
    "WindowFunction",
    "create_window",
]
