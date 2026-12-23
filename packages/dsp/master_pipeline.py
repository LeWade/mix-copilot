"""Composable streaming master-bus processing pipeline."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .compressor import Compressor, CompressorAnalysis, CompressorSettings
from .limiter import Limiter, LimiterAnalysis, LimiterSettings
from .loudness_normalizer import LoudnessNormalizer, LoudnessNormalizerSettings
from .lufs import LUFSAnalyzer
from .parametric_eq import EQBand, ParametricEQ
from .spectrum_analyzer import SpectrumAnalyzer
from .true_peak import TruePeakMeter, TruePeakSettings
from .types import SpectrumAnalysis

MasterSamples = NDArray[np.float32] | NDArray[np.float64]


class _Float32Processor(Protocol):
    """Existing processor interface used for float32-only DSP modules."""

    def __call__(self, samples: NDArray[np.float32]) -> NDArray[np.float32]: ...


class MasterStage(str, Enum):  # noqa: UP042 -- retain str enum compatibility
    """Independently switchable processing and analysis stages."""

    INPUT_GAIN = "input_gain"
    EQ = "eq"
    COMPRESSOR = "compressor"
    LIMITER = "limiter"
    LOUDNESS_NORMALIZER = "loudness_normalizer"
    OUTPUT_GAIN = "output_gain"
    ANALYSIS = "analysis"


@dataclass(frozen=True, slots=True)
class ParametricEQSettings:
    """Settings for the existing :class:`ParametricEQ` processor."""

    bands: tuple[EQBand, ...] = ()

    def __init__(self, bands: Sequence[EQBand] = ()) -> None:
        object.__setattr__(self, "bands", tuple(bands))


@dataclass(frozen=True, slots=True)
class MasterPipelineSettings:
    """Master stage configuration and settings injected into DSP processors.

    Processing stages are disabled by default, yielding a pass-through master
    with analysis enabled. Stages run in fixed order: input gain, EQ,
    compressor, limiter, loudness normalizer, output gain, then analysis.
    """

    sample_rate: int
    input_gain_db: float = 0.0
    output_gain_db: float = 0.0
    input_gain_enabled: bool = False
    eq_enabled: bool = False
    compressor_enabled: bool = False
    limiter_enabled: bool = False
    loudness_normalizer_enabled: bool = False
    output_gain_enabled: bool = False
    analysis_enabled: bool = True
    bypass: bool = False
    eq_settings: ParametricEQSettings = ParametricEQSettings()
    compressor_settings: CompressorSettings = CompressorSettings()
    limiter_settings: LimiterSettings = LimiterSettings()
    loudness_normalizer_settings: LoudnessNormalizerSettings = (
        LoudnessNormalizerSettings()
    )

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sample_rate, int)
            or isinstance(self.sample_rate, bool)
            or self.sample_rate <= 0
        ):
            raise ValueError("sample_rate must be a positive integer")
        if not isfinite(self.input_gain_db) or not isfinite(self.output_gain_db):
            raise ValueError("input_gain_db and output_gain_db must be finite")
        for field_name in (
            "input_gain_enabled",
            "eq_enabled",
            "compressor_enabled",
            "limiter_enabled",
            "loudness_normalizer_enabled",
            "output_gain_enabled",
            "analysis_enabled",
            "bypass",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"{field_name} must be a bool")


@dataclass(frozen=True, slots=True)
class MasterPipelineAnalysis:
    """Loudness, peak, gain-reduction, spectrum, and latency readings."""

    integrated_lufs: float
    short_term_lufs: float
    momentary_lufs: float
    lra: float | None
    sample_peak: float
    true_peak: float
    gain_reduction_db: float
    spectrum: SpectrumAnalysis | None
    processing_latency_samples: int


@dataclass(frozen=True, slots=True)
class MasterPipelineResult:
    """Processed output and optional measurements for one signal block."""

    samples: MasterSamples
    analysis: MasterPipelineAnalysis | None


class MasterPipeline:
    """Compose existing DSP processors in a configurable mastering chain.

    ``process`` resets all stream state and processes one complete signal.
    ``process_block`` preserves state between calls. Runtime stage control is
    available through :meth:`set_stage_enabled`; ``set_bypass`` controls the
    entire chain. Inputs and outputs preserve float32/float64 dtype and mono or
    stereo layout. Internally, existing float32-only processors receive a
    float32 view and their outputs are converted back to the input dtype.
    """

    def __init__(self, settings: MasterPipelineSettings) -> None:
        self.settings = settings
        self._enabled = {
            MasterStage.INPUT_GAIN: settings.input_gain_enabled,
            MasterStage.EQ: settings.eq_enabled,
            MasterStage.COMPRESSOR: settings.compressor_enabled,
            MasterStage.LIMITER: settings.limiter_enabled,
            MasterStage.LOUDNESS_NORMALIZER: settings.loudness_normalizer_enabled,
            MasterStage.OUTPUT_GAIN: settings.output_gain_enabled,
            MasterStage.ANALYSIS: settings.analysis_enabled,
        }
        self._eq = ParametricEQ(settings.sample_rate, settings.eq_settings.bands)
        self._compressor = Compressor(
            settings.sample_rate, settings.compressor_settings
        )
        self._limiter = Limiter(settings.sample_rate, settings.limiter_settings)
        self._normalizer = LoudnessNormalizer(
            settings.sample_rate, settings.loudness_normalizer_settings
        )
        self._lufs = LUFSAnalyzer()
        self._spectrum = SpectrumAnalyzer()
        self._true_peak: TruePeakMeter | None = None
        self._channels: int | None = None
        self._dtype: np.dtype[np.float32] | np.dtype[np.float64] | None = None
        self._bypass = settings.bypass

    def set_stage_enabled(self, stage: MasterStage | str, enabled: bool) -> None:
        """Enable or disable a stage without rebuilding the pipeline."""
        try:
            normalized = stage if isinstance(stage, MasterStage) else MasterStage(stage)
        except ValueError as error:
            raise ValueError(f"unknown master stage: {stage}") from error
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        self._enabled[normalized] = enabled

    def set_bypass(self, bypass: bool) -> None:
        """Enable or disable whole-pipeline bypass at runtime."""
        if not isinstance(bypass, bool):
            raise TypeError("bypass must be a bool")
        self._bypass = bypass

    def process(self, samples: MasterSamples) -> MasterPipelineResult:
        """Reset stream state and process a complete offline signal."""
        self.reset()
        return self.process_block(samples)

    def process_block(self, samples: MasterSamples) -> MasterPipelineResult:
        """Process a consecutive streaming block and retain stage state."""
        block, channels = self._validate(samples)
        if self._channels is not None and channels != self._channels:
            raise ValueError("channel count changed; call reset before reuse")
        if self._dtype is not None and block.dtype != self._dtype:
            raise TypeError("sample dtype changed; call reset before reuse")
        self._channels = channels
        self._dtype = block.dtype
        original_dtype = block.dtype
        result = block.copy()
        if not self._bypass:
            if self._enabled[MasterStage.INPUT_GAIN]:
                result = self._apply_gain(result, self.settings.input_gain_db)
            if self._enabled[MasterStage.EQ]:
                result = self._apply_float32_processor(result, self._eq.process)
            if self._enabled[MasterStage.COMPRESSOR]:
                result = self._apply_float32_processor(result, self._compressor.process)
            if self._enabled[MasterStage.LIMITER]:
                result = self._apply_float32_processor(result, self._limiter.process)
            if self._enabled[MasterStage.LOUDNESS_NORMALIZER]:
                normalized = self._normalizer.process_block(
                    np.asarray(result, dtype=original_dtype)
                )
                result = np.asarray(normalized.samples, dtype=original_dtype)
            if self._enabled[MasterStage.OUTPUT_GAIN]:
                result = self._apply_gain(result, self.settings.output_gain_db)

        analysis = (
            self._analyze(result, channels)
            if self._enabled[MasterStage.ANALYSIS]
            else None
        )
        return MasterPipelineResult(
            samples=np.asarray(result, dtype=original_dtype), analysis=analysis
        )

    def reset(self) -> None:
        """Clear all processor, meter, dtype, and channel state."""
        self._eq.reset()
        self._compressor.reset()
        self._limiter.reset()
        self._normalizer.reset()
        if self._true_peak is not None:
            self._true_peak.reset()
        self._true_peak = None
        self._channels = None
        self._dtype = None

    def _analyze(self, samples: MasterSamples, channels: int) -> MasterPipelineAnalysis:
        float32_samples = np.asarray(samples, dtype=np.float32)
        lufs = self._lufs.analyze(float32_samples, self.settings.sample_rate)
        if self._true_peak is None:
            self._true_peak = TruePeakMeter(
                TruePeakSettings(self.settings.sample_rate, channels=channels)
            )
        peaks = self._true_peak.process_block(samples)
        spectrum = self._spectrum.analyze(float32_samples, self.settings.sample_rate)
        compressor_analysis: CompressorAnalysis | None = self._compressor.last_analysis
        limiter_analysis: LimiterAnalysis | None = self._limiter.last_analysis
        reduction_values = [
            compressor_analysis.maximum_gain_reduction_db
            if compressor_analysis is not None
            and self._enabled[MasterStage.COMPRESSOR]
            and not self._bypass
            else 0.0,
            limiter_analysis.maximum_gain_reduction_db
            if limiter_analysis is not None
            and self._enabled[MasterStage.LIMITER]
            and not self._bypass
            else 0.0,
        ]
        return MasterPipelineAnalysis(
            integrated_lufs=lufs.integrated_lufs,
            short_term_lufs=lufs.short_term_lufs,
            momentary_lufs=lufs.momentary_lufs,
            lra=None,
            sample_peak=peaks.sample_peak,
            true_peak=peaks.true_peak,
            gain_reduction_db=max(reduction_values),
            spectrum=spectrum,
            processing_latency_samples=self._processing_latency(),
        )

    def _processing_latency(self) -> int:
        latency = 0
        if not self._bypass and self._enabled[MasterStage.COMPRESSOR]:
            latency += round(
                self.settings.compressor_settings.lookahead_seconds
                * self.settings.sample_rate
            )
        if not self._bypass and self._enabled[MasterStage.LIMITER]:
            latency += round(
                self.settings.limiter_settings.lookahead_seconds
                * self.settings.sample_rate
            )
        return latency

    @staticmethod
    def _apply_gain(samples: MasterSamples, gain_db: float) -> MasterSamples:
        gain = 10.0 ** (gain_db / 20.0)
        return np.asarray(samples * gain, dtype=samples.dtype)

    @staticmethod
    def _apply_float32_processor(
        samples: MasterSamples, processor: _Float32Processor
    ) -> MasterSamples:
        output = processor(np.asarray(samples, dtype=np.float32))
        return np.asarray(output, dtype=samples.dtype)

    @staticmethod
    def _validate(samples: MasterSamples) -> tuple[MasterSamples, int]:
        if samples.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("master pipeline input must be float32 or float64")
        if samples.ndim == 1:
            channels = 1
        elif samples.ndim == 2 and samples.shape[1] in (1, 2):
            channels = samples.shape[1]
        else:
            raise ValueError("master pipeline input must be mono or stereo")
        if samples.shape[0] == 0:
            raise ValueError("master pipeline input must not be empty")
        if not np.all(np.isfinite(samples)):
            raise ValueError("master pipeline input must be finite")
        return samples, channels


__all__ = [
    "MasterPipeline",
    "MasterPipelineAnalysis",
    "MasterPipelineResult",
    "MasterPipelineSettings",
    "MasterStage",
    "ParametricEQSettings",
]
