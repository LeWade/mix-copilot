"""ITU-R BS.1770 oversampled sample and true-peak metering."""

from dataclasses import dataclass
from math import log10

import numpy as np
from numpy.typing import NDArray

TruePeakSamples = NDArray[np.float32] | NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TruePeakSettings:
    """Configuration for true-peak estimation.

    Args:
        sample_rate: Input sample rate. Supported values are 44.1, 48, 88.2,
            and 96 kHz.
        oversampling_factor: Polyphase interpolation factor, either 4 or 8.
        channels: Configured channel count, either mono (1) or stereo (2).
    """

    sample_rate: int
    oversampling_factor: int = 4
    channels: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.sample_rate, int)
            or isinstance(self.sample_rate, bool)
            or self.sample_rate not in (44_100, 48_000, 88_200, 96_000)
        ):
            raise ValueError("sample_rate must be 44100, 48000, 88200, or 96000")
        if (
            not isinstance(self.oversampling_factor, int)
            or isinstance(self.oversampling_factor, bool)
            or self.oversampling_factor not in (4, 8)
        ):
            raise ValueError("oversampling_factor must be 4 or 8")
        if (
            not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or self.channels not in (1, 2)
        ):
            raise ValueError("channels must be 1 (mono) or 2 (stereo)")


@dataclass(frozen=True, slots=True)
class TruePeakAnalysis:
    """Peak readings accumulated across the processed signal or stream.

    Linear peak values preserve float headroom and may exceed 1.0. Decibel
    values use dBFS reference to 1.0; silence is negative infinity.
    """

    sample_peak: float
    true_peak: float
    true_peak_dbfs: float
    sample_peak_dbfs: float


# The 12-tap phases are the ITU-R BS.1770-5 Annex 2, order-48 4-phase FIR.
_ITU_PHASES = np.asarray(
    [
        [
            0.001708984375,
            0.010986328125,
            -0.0196533203125,
            0.033203125,
            -0.0594482421875,
            0.1373291015625,
            0.97216796875,
            -0.102294921875,
            0.047607421875,
            -0.026611328125,
            0.014892578125,
            -0.00830078125,
        ],
        [
            -0.0291748046875,
            0.029296875,
            -0.0517578125,
            0.089111328125,
            -0.16650390625,
            0.465087890625,
            0.77978515625,
            -0.2003173828125,
            0.1015625,
            -0.0582275390625,
            0.0330810546875,
            -0.0189208984375,
        ],
        [
            -0.0189208984375,
            0.0330810546875,
            -0.0582275390625,
            0.1015625,
            -0.2003173828125,
            0.77978515625,
            0.465087890625,
            -0.16650390625,
            0.089111328125,
            -0.0517578125,
            0.029296875,
            -0.0291748046875,
        ],
        [
            -0.00830078125,
            0.014892578125,
            -0.026611328125,
            0.047607421875,
            -0.102294921875,
            0.97216796875,
            0.1373291015625,
            -0.0594482421875,
            0.033203125,
            -0.0196533203125,
            0.010986328125,
            0.001708984375,
        ],
    ],
    dtype=np.float64,
)


class TruePeakMeter:
    """Measure sample and inter-sample peaks with stateful FIR oversampling.

    ``process_block`` appends one consecutive streaming block and returns
    cumulative readings. Call ``reset`` to begin a new stream. ``process`` is
    an offline convenience that resets state, analyzes its input, then drains
    the interpolation FIR tail so end-of-file peaks are included.
    """

    def __init__(self, settings: TruePeakSettings) -> None:
        self.settings = settings
        if settings.oversampling_factor == 4:
            self._phases = _ITU_PHASES
        else:
            taps = settings.oversampling_factor * 12
            positions = np.arange(taps, dtype=np.float64) - (taps - 1) / 2
            prototype = np.asarray(
                np.sinc(positions / settings.oversampling_factor)
                * np.kaiser(taps, 8.6),
                dtype=np.float64,
            )
            prototype *= settings.oversampling_factor / np.sum(prototype)
            self._phases = prototype.reshape((12, settings.oversampling_factor)).T
        self._history = np.zeros((12, settings.channels), dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """Clear FIR history and all accumulated peak readings."""
        self._history.fill(0.0)
        self._sample_peak = 0.0
        self._true_peak = 0.0
        self._dtype: np.dtype[np.float32] | np.dtype[np.float64] | None = None

    def process_block(self, samples: TruePeakSamples) -> TruePeakAnalysis:
        """Process a consecutive mono or stereo block and return stream peaks.

        Input is shaped ``(frames,)`` for mono or ``(frames, channels)``.
        Dtype and channel layout must remain unchanged until reset.
        """
        block = self._validate(samples)
        if self._dtype is not None and block.dtype != self._dtype:
            raise TypeError("sample dtype changed; call reset before reuse")
        self._dtype = block.dtype
        values = block.reshape((-1, 1)) if block.ndim == 1 else block
        for frame in values:
            self._sample_peak = max(self._sample_peak, float(np.max(np.abs(frame))))
            self._history[:-1] = self._history[1:]
            self._history[-1] = frame
            for phase in self._phases:
                interpolated = self._history[::-1].T @ phase
                self._true_peak = max(
                    self._true_peak, float(np.max(np.abs(interpolated)))
                )
        self._true_peak = max(self._true_peak, self._sample_peak)
        return self._result()

    def process(self, samples: TruePeakSamples) -> TruePeakAnalysis:
        """Analyze a complete signal independently, including FIR tail."""
        self.reset()
        self.process_block(samples)
        zeros = np.zeros((6, self.settings.channels), dtype=np.float64)
        for frame in zeros:
            self._history[:-1] = self._history[1:]
            self._history[-1] = frame
            for phase in self._phases:
                interpolated = self._history[::-1].T @ phase
                self._true_peak = max(
                    self._true_peak, float(np.max(np.abs(interpolated)))
                )
        return self._result()

    def _validate(self, samples: TruePeakSamples) -> TruePeakSamples:
        if samples.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("samples must have float32 or float64 dtype")
        if samples.ndim == 1:
            if self.settings.channels != 1:
                raise ValueError("mono input does not match configured channels")
        elif samples.ndim == 2:
            if samples.shape[1] != self.settings.channels:
                raise ValueError("input channel count does not match settings")
        else:
            raise ValueError("samples must have shape (frames,) or (frames, channels)")
        if samples.shape[0] == 0:
            raise ValueError("samples must not be empty")
        if not np.all(np.isfinite(samples)):
            raise ValueError("samples must contain only finite values")
        return samples

    def _result(self) -> TruePeakAnalysis:
        return TruePeakAnalysis(
            sample_peak=self._sample_peak,
            true_peak=self._true_peak,
            true_peak_dbfs=_dbfs(self._true_peak),
            sample_peak_dbfs=_dbfs(self._sample_peak),
        )


def _dbfs(value: float) -> float:
    return 20.0 * log10(value) if value > 0.0 else float("-inf")


__all__ = ["TruePeakAnalysis", "TruePeakMeter", "TruePeakSettings"]
