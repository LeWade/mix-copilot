"""ITU-R BS.1770 K-weighted loudness measurements for mono and stereo audio."""

from dataclasses import dataclass
from math import log10
from typing import Protocol, cast

import numpy as np

from scipy import signal

from .types import AudioSignal, ChannelLayout

_SUPPORTED_SAMPLE_RATES = frozenset({44_100, 48_000, 88_200, 96_000})
_ABSOLUTE_GATE_LUFS = -70.0
_RELATIVE_GATE_LU = -10.0
_MOMENTARY_SECONDS = 0.4
_SHORT_TERM_SECONDS = 3.0
_INTEGRATED_STEP_SECONDS = 0.1
_LOUDNESS_OFFSET = -0.691


class _SignalFilter(Protocol):
    """Typed view of SciPy filtering functions missing from its stubs."""

    def lfilter(
        self, b: np.ndarray, a: np.ndarray, samples: np.ndarray
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class LUFSAnalysis:
    """Integrated, short-term, and momentary loudness in LUFS.

    Short-term and momentary values describe the final complete measurement
    window, or the whole input when it is shorter than that window. Silence
    and windows below the applicable gate are represented as negative infinity.
    """

    integrated_lufs: float
    short_term_lufs: float
    momentary_lufs: float
    sample_rate: int
    channel_layout: ChannelLayout


class LUFSAnalyzer:
    """Measure BS.1770 K-weighted integrated, short-term, and momentary LUFS.

    Supports float32 mono and stereo arrays at 44.1, 48, 88.2, and 96 kHz.
    Integrated loudness uses 400 ms blocks with 75% overlap, the -70 LUFS
    absolute gate, and the -10 LU relative gate. Short-term uses 3 seconds;
    momentary uses 400 ms. LRA and true-peak measurement are not included.
    """

    def analyze(self, samples: AudioSignal, sample_rate: int) -> LUFSAnalysis:
        """Analyze an audio signal and return its three loudness readings.

        Args:
            samples: Non-empty float32 mono ``(frames,)`` or channel-last
                ``(frames, 1)`` / ``(frames, 2)`` samples.
            sample_rate: One of 44100, 48000, 88200, or 96000 Hz.

        Returns:
            Typed integrated, short-term, and momentary LUFS values.

        Raises:
            TypeError: Input samples are not float32.
            ValueError: Input is empty, has an unsupported channel shape, or
                uses an unsupported sample rate.
        """
        signal_array, channel_layout = self._validated_samples(samples, sample_rate)
        weighted = self._k_weight(signal_array, sample_rate)
        frame_count = weighted.shape[0]
        momentary_size = min(
            frame_count, self._window_size(sample_rate, _MOMENTARY_SECONDS)
        )
        short_term_size = min(
            frame_count, self._window_size(sample_rate, _SHORT_TERM_SECONDS)
        )
        momentary_power = self._mean_channel_power(weighted[-momentary_size:, :])
        short_term_power = self._mean_channel_power(weighted[-short_term_size:, :])
        integrated_lufs = self._integrated_loudness(weighted, sample_rate)

        return LUFSAnalysis(
            integrated_lufs=integrated_lufs,
            short_term_lufs=self._to_lufs(short_term_power),
            momentary_lufs=self._to_lufs(momentary_power),
            sample_rate=sample_rate,
            channel_layout=channel_layout,
        )

    @classmethod
    def _integrated_loudness(cls, weighted: np.ndarray, sample_rate: int) -> float:
        block_size = min(
            weighted.shape[0], cls._window_size(sample_rate, _MOMENTARY_SECONDS)
        )
        step_size = max(1, round(sample_rate * _INTEGRATED_STEP_SECONDS))
        starts = list(range(0, weighted.shape[0] - block_size + 1, step_size))
        powers = [
            cls._mean_channel_power(weighted[start : start + block_size, :])
            for start in starts
        ]
        absolute_gated = [
            power for power in powers if cls._to_lufs(power) >= _ABSOLUTE_GATE_LUFS
        ]
        if not absolute_gated:
            return float("-inf")
        relative_threshold = (
            cls._to_lufs(float(np.mean(absolute_gated))) + _RELATIVE_GATE_LU
        )
        gated = [
            power
            for power in absolute_gated
            if cls._to_lufs(power) >= relative_threshold
        ]
        return cls._to_lufs(float(np.mean(gated))) if gated else float("-inf")

    @staticmethod
    def _mean_channel_power(samples: np.ndarray) -> float:
        return float(np.sum(np.mean(np.square(samples), axis=0, dtype=np.float64)))

    @staticmethod
    def _to_lufs(power: float) -> float:
        return _LOUDNESS_OFFSET + 10.0 * log10(power) if power > 0 else float("-inf")

    @staticmethod
    def _window_size(sample_rate: int, duration_seconds: float) -> int:
        return round(sample_rate * duration_seconds)

    @staticmethod
    def _k_weight(samples: np.ndarray, sample_rate: int) -> np.ndarray:
        shelf_gain_db = 3.999843853973347
        shelf_frequency = 1681.974450955533
        shelf_q = 0.7071752369554196
        shelf_k = np.tan(np.pi * shelf_frequency / sample_rate)
        shelf_vh = 10.0 ** (shelf_gain_db / 20.0)
        shelf_vb = shelf_vh**0.4996667741545416
        shelf_a0 = 1.0 + shelf_k / shelf_q + shelf_k**2
        shelf_b = np.array(
            [
                (shelf_vh + shelf_vb * shelf_k / shelf_q + shelf_k**2) / shelf_a0,
                2.0 * (shelf_k**2 - shelf_vh) / shelf_a0,
                (shelf_vh - shelf_vb * shelf_k / shelf_q + shelf_k**2) / shelf_a0,
            ],
            dtype=np.float64,
        )
        shelf_a = np.array(
            [
                1.0,
                2.0 * (shelf_k**2 - 1.0) / shelf_a0,
                (1.0 - shelf_k / shelf_q + shelf_k**2) / shelf_a0,
            ],
            dtype=np.float64,
        )
        highpass_frequency = 38.13547087602444
        highpass_q = 0.5003270373238773
        highpass_k = np.tan(np.pi * highpass_frequency / sample_rate)
        highpass_a0 = 1.0 + highpass_k / highpass_q + highpass_k**2
        highpass_b = np.array(
            [1.0 / highpass_a0, -2.0 / highpass_a0, 1.0 / highpass_a0],
            dtype=np.float64,
        )
        highpass_a = np.array(
            [
                1.0,
                2.0 * (highpass_k**2 - 1.0) / highpass_a0,
                (1.0 - highpass_k / highpass_q + highpass_k**2) / highpass_a0,
            ],
            dtype=np.float64,
        )

        scipy_filter = cast(_SignalFilter, signal)
        weighted = np.empty(samples.shape, dtype=np.float64)
        for channel in range(samples.shape[1]):
            stage_one = scipy_filter.lfilter(shelf_b, shelf_a, samples[:, channel])
            weighted[:, channel] = scipy_filter.lfilter(
                highpass_b, highpass_a, stage_one
            )
        return weighted

    @staticmethod
    def _validated_samples(
        samples: AudioSignal, sample_rate: int
    ) -> tuple[np.ndarray, ChannelLayout]:
        array = np.asarray(samples)
        if array.dtype != np.dtype(np.float32):
            raise TypeError("LUFS input samples must have dtype float32")
        if sample_rate not in _SUPPORTED_SAMPLE_RATES:
            raise ValueError("sample_rate must be 44100, 48000, 88200, or 96000 Hz")
        if array.ndim == 0 or array.shape[0] == 0:
            raise ValueError("LUFS input must contain at least one frame")
        if array.ndim == 1:
            return array.astype(np.float64).reshape(-1, 1), ChannelLayout.MONO
        if array.ndim == 2 and array.shape[1] == 1:
            return array.astype(np.float64), ChannelLayout.MONO
        if array.ndim == 2 and array.shape[1] == 2:
            return array.astype(np.float64), ChannelLayout.STEREO
        raise ValueError("LUFS input must contain one mono or two stereo channels")


__all__ = ["LUFSAnalysis", "LUFSAnalyzer"]
