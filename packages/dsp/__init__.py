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
from .compressor import (
    Compressor,
    CompressorAnalysis,
    CompressorSettings,
    DetectorMode,
    KneeType,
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
from .limiter import Limiter, LimiterAnalysis, LimiterSettings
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
    "Compressor",
    "CompressorAnalysis",
    "CompressorSettings",
    "DetectorMode",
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
    "Limiter",
    "LimiterAnalysis",
    "LimiterSettings",
    "KneeType",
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
