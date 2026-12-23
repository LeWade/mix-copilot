"""Streaming and offline loudness normalization for mono/stereo audio."""

from dataclasses import dataclass
from math import isfinite, log10

import numpy as np
from numpy.typing import NDArray

from .limiter import Limiter, LimiterSettings
from .lufs import LUFSAnalyzer
from .true_peak import TruePeakMeter, TruePeakSettings

NormalizerSamples = NDArray[np.float32] | NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LoudnessNormalizerSettings:
    """Target loudness, peak ceiling, and allowed gain range.

    Args:
        target_lufs: Desired integrated loudness in LUFS.
        true_peak_ceiling: Maximum true-peak level in dBTP, at or below 0.
        dual_pass: Mark offline operation as measure-then-process. Streaming
            blocks are always measured before applying their gain.
        use_limiter: Use the existing limiter when requested gain would exceed
            the true-peak ceiling. A final gain guard enforces the ceiling.
        max_gain_db: Largest allowed positive gain.
        min_gain_db: Most negative allowed gain.
    """

    target_lufs: float = -14.0
    true_peak_ceiling: float = -1.0
    dual_pass: bool = True
    use_limiter: bool = True
    max_gain_db: float = 12.0
    min_gain_db: float = -24.0

    def __post_init__(self) -> None:
        numeric_values = (
            self.target_lufs,
            self.true_peak_ceiling,
            self.max_gain_db,
            self.min_gain_db,
        )
        if not all(isfinite(value) for value in numeric_values):
            raise ValueError("loudness, ceiling, and gain settings must be finite")
        if self.target_lufs > 0.0:
            raise ValueError("target_lufs must be at or below 0 LUFS")
        if self.true_peak_ceiling > 0.0:
            raise ValueError("true_peak_ceiling must be at or below 0 dBTP")
        if self.min_gain_db > self.max_gain_db:
            raise ValueError("min_gain_db must not exceed max_gain_db")
        if not isinstance(self.dual_pass, bool) or not isinstance(
            self.use_limiter, bool
        ):
            raise TypeError("dual_pass and use_limiter must be bool values")


@dataclass(frozen=True, slots=True)
class LoudnessNormalizationResult:
    """Normalized samples and loudness/true-peak readings for one signal.

    ``measured_lufs`` and peak readings describe the input and output of the
    operation. Silence is represented as negative infinity for LUFS and dBTP.
    """

    samples: NormalizerSamples
    measured_lufs: float
    applied_gain_db: float
    true_peak_before: float
    true_peak_after: float
    limited: bool


class LoudnessNormalizer:
    """Normalize offline signals or streaming blocks to target integrated LUFS.

    The offline :meth:`normalize` method measures the complete input before
    applying gain. :meth:`process_block` measures each block independently and
    retains limiter and true-peak meter state between blocks. Inputs may be
    float32 or float64 and mono ``(frames,)`` or channel-last mono/stereo.
    """

    def __init__(self, sample_rate: int, settings: LoudnessNormalizerSettings) -> None:
        if sample_rate not in (44_100, 48_000, 88_200, 96_000):
            raise ValueError("sample_rate must be 44100, 48000, 88200, or 96000")
        self.sample_rate = sample_rate
        self.settings = settings
        self._lufs = LUFSAnalyzer()
        self._limiter: Limiter | None = None
        self._true_peak_before: TruePeakMeter | None = None
        self._true_peak_after: TruePeakMeter | None = None
        self._channels: int | None = None
        self._dtype: np.dtype[np.float32] | np.dtype[np.float64] | None = None

    def normalize(self, samples: NormalizerSamples) -> LoudnessNormalizationResult:
        """Measure and normalize a complete signal independently.

        This method resets any streaming state. It uses the requested dual-pass
        policy: the first pass measures integrated LUFS and input true peak;
        the second applies bounded gain, optional limiting, and verifies output
        true peak.
        """
        self.reset()
        block = self._validate(samples, streaming=False)
        return self._normalize_block(block, streaming=False)

    def process_block(self, samples: NormalizerSamples) -> LoudnessNormalizationResult:
        """Normalize one streaming block while retaining meter/limiter state.

        Each block is independently measured to provide an immediate output.
        Channel count and dtype must remain fixed until :meth:`reset`.
        """
        block = self._validate(samples, streaming=True)
        return self._normalize_block(block, streaming=True)

    def reset(self) -> None:
        """Clear channel, dtype, true-peak, and limiter state."""
        self._channels = None
        self._dtype = None
        if self._limiter is not None:
            self._limiter.reset()
        self._true_peak_before = None
        self._true_peak_after = None

    def _normalize_block(
        self, block: NormalizerSamples, *, streaming: bool
    ) -> LoudnessNormalizationResult:
        channels = 1 if block.ndim == 1 else block.shape[1]
        lufs_samples = np.asarray(block, dtype=np.float32)
        measured_lufs = self._lufs.analyze(
            lufs_samples, self.sample_rate
        ).integrated_lufs
        before_meter = self._meter(channels, after=False)
        before = (
            before_meter.process_block(block).true_peak
            if streaming
            else before_meter.process(block).true_peak
        )

        if not isfinite(measured_lufs):
            desired_gain_db = 0.0
        else:
            desired_gain_db = self.settings.target_lufs - measured_lufs
        desired_gain_db = min(
            self.settings.max_gain_db,
            max(self.settings.min_gain_db, desired_gain_db),
        )
        ceiling_linear = 10.0 ** (self.settings.true_peak_ceiling / 20.0)
        ceiling_gain_db = (
            self.settings.true_peak_ceiling - _dbtp(before)
            if before > 0.0
            else self.settings.max_gain_db
        )
        limited = self.settings.use_limiter and desired_gain_db > ceiling_gain_db
        applied_gain_db = desired_gain_db
        if not self.settings.use_limiter:
            applied_gain_db = min(applied_gain_db, ceiling_gain_db)

        gain = 10.0 ** (applied_gain_db / 20.0)
        output = np.asarray(block * gain, dtype=block.dtype)
        if limited:
            limiter = self._get_limiter()
            limiter_input = np.asarray(output, dtype=np.float32)
            output = np.asarray(limiter.process(limiter_input), dtype=block.dtype)

        after_meter = self._meter(channels, after=True)
        after = (
            after_meter.process_block(output).true_peak
            if streaming
            else after_meter.process(output).true_peak
        )
        if after > ceiling_linear:
            safety_gain = ceiling_linear / after
            output = np.asarray(output * safety_gain, dtype=block.dtype)
            applied_gain_db += 20.0 * log10(safety_gain)
            after_meter.reset()
            after = (
                after_meter.process_block(output).true_peak
                if streaming
                else after_meter.process(output).true_peak
            )
        return LoudnessNormalizationResult(
            samples=output,
            measured_lufs=measured_lufs,
            applied_gain_db=applied_gain_db,
            true_peak_before=before,
            true_peak_after=after,
            limited=limited,
        )

    def _validate(
        self, samples: NormalizerSamples, *, streaming: bool
    ) -> NormalizerSamples:
        if samples.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("samples must have float32 or float64 dtype")
        if samples.ndim == 1:
            channels = 1
        elif samples.ndim == 2 and samples.shape[1] in (1, 2):
            channels = samples.shape[1]
        else:
            raise ValueError("samples must be mono or stereo channel-last audio")
        if samples.shape[0] == 0:
            raise ValueError("samples must not be empty")
        if not np.all(np.isfinite(samples)):
            raise ValueError("samples must contain only finite values")
        if streaming and self._channels is not None and channels != self._channels:
            raise ValueError("channel count changed; call reset before reuse")
        if streaming and self._dtype is not None and samples.dtype != self._dtype:
            raise TypeError("sample dtype changed; call reset before reuse")
        if streaming:
            self._channels = channels
            self._dtype = samples.dtype
        return samples

    def _meter(self, channels: int, *, after: bool) -> TruePeakMeter:
        meter = self._true_peak_after if after else self._true_peak_before
        if meter is None:
            meter = TruePeakMeter(
                TruePeakSettings(sample_rate=self.sample_rate, channels=channels)
            )
            if after:
                self._true_peak_after = meter
            else:
                self._true_peak_before = meter
        return meter

    def _get_limiter(self) -> Limiter:
        if self._limiter is None:
            self._limiter = Limiter(
                self.sample_rate,
                LimiterSettings(
                    ceiling_dbfs=self.settings.true_peak_ceiling,
                    threshold_db=self.settings.true_peak_ceiling,
                    attack_seconds=None,
                    lookahead_seconds=0.0,
                ),
            )
        return self._limiter


def _dbtp(peak: float) -> float:
    return 20.0 * log10(peak) if peak > 0.0 else float("-inf")


__all__ = [
    "LoudnessNormalizationResult",
    "LoudnessNormalizer",
    "LoudnessNormalizerSettings",
]
