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
from .loudness_normalizer import (
    LoudnessNormalizationResult,
    LoudnessNormalizer,
    LoudnessNormalizerSettings,
)
from .lufs import LUFSAnalysis, LUFSAnalyzer
from .oversampling import (
    OversamplingEngine,
    OversamplingFactor,
    OversamplingResult,
    OversamplingSettings,
)
from .parametric_eq import EQBand, EQBandType, ParametricEQ
from .spectrum import (
    AveragingMode,
    PeakBins,
    SpectrumFloatArray,
    SpectrumFrame,
    SpectrumSettings,
    WindowType,
)
from .spectrum import SpectrumAnalyzer as StreamingSpectrumAnalyzer
from .spectrum_analyzer import SpectrumAnalyzer
from .true_peak import TruePeakAnalysis, TruePeakMeter, TruePeakSettings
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
    "AveragingMode",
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
    "LoudnessNormalizationResult",
    "LoudnessNormalizer",
    "LoudnessNormalizerSettings",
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
    "OversamplingEngine",
    "OversamplingFactor",
    "OversamplingResult",
    "OversamplingSettings",
    "PhaseSpectrum",
    "ParametricEQ",
    "PeakBins",
    "Spectrum",
    "SpectrumAnalysis",
    "SpectrumAnalyzer",
    "SpectrumFloatArray",
    "SpectrumFrame",
    "SpectrumSettings",
    "StreamingSpectrumAnalyzer",
    "StereoSamples",
    "TruePeakAnalysis",
    "TruePeakMeter",
    "TruePeakSettings",
    "UnsupportedFormatError",
    "WindowSamples",
    "WindowFunction",
    "WindowType",
    "create_window",
]
