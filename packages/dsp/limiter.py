"""Stateful brickwall sample-peak limiting for float32 mono/stereo audio."""

from dataclasses import dataclass
from math import exp, isfinite, log, log10

import numpy as np

from .types import AudioSignal, ChannelLayout


@dataclass(frozen=True, slots=True)
class LimiterSettings:
    """Validated sample-peak limiter settings.

    ``threshold_db`` is the level at which detector attenuation begins;
    attenuation targets the lower of threshold and output ceiling.
    ``ceiling_dbfs`` is the guaranteed maximum output sample level. Attack and
    release are in seconds. ``attack_seconds=None`` selects instantaneous
    attack. ISP oversampling is not enabled; ceiling protection currently
    guarantees sample-peak level only.
    """

    ceiling_dbfs: float = -1.0
    threshold_db: float = -1.0
    release_seconds: float = 0.05
    attack_seconds: float | None = None
    lookahead_seconds: float = 0.005
    stereo_linked: bool = True
    bypass: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.ceiling_dbfs) or self.ceiling_dbfs > 0.0:
            raise ValueError("ceiling_dbfs must be finite and at or below 0 dBFS")
        if not isfinite(self.threshold_db) or self.threshold_db > 0.0:
            raise ValueError("threshold_db must be finite and at or below 0 dBFS")
        if not isfinite(self.release_seconds) or self.release_seconds < 0.0:
            raise ValueError("release_seconds must be finite and non-negative")
        if self.attack_seconds is not None and (
            not isfinite(self.attack_seconds) or self.attack_seconds < 0.0
        ):
            raise ValueError("attack_seconds must be finite and non-negative")
        if not isfinite(self.lookahead_seconds) or self.lookahead_seconds < 0.0:
            raise ValueError("lookahead_seconds must be finite and non-negative")
        if not isinstance(self.stereo_linked, bool):
            raise TypeError("stereo_linked must be a bool")
        if not isinstance(self.bypass, bool):
            raise TypeError("bypass must be a bool")


@dataclass(frozen=True, slots=True)
class LimiterAnalysis:
    """Peak and gain-reduction readings for one limiter block."""

    input_peak: float
    output_peak: float
    maximum_gain_reduction_db: float
    mean_gain_reduction_db: float
    frames_processed: int
    channel_layout: ChannelLayout


class Limiter:
    """Stateful brickwall sample-peak limiter for mono and stereo streams.

    The limiter preserves detector and lookahead state between calls. It uses
    one output allocation per block and preallocates delay and envelope state;
    the per-sample loop creates no temporary arrays. Its output guard applies
    gain rather than hard clipping, and guarantees output samples do not
    exceed ``ceiling_dbfs``. Bypass disables envelope limiting but retains the
    output ceiling guard. ISP-safe oversampled detection is reserved for a
    future detector extension and is not currently calculated.

    Args:
        sample_rate: Positive sample rate in Hz.
        settings: Ceiling, threshold, timing, channel-link, and bypass settings.

    Raises:
        ValueError: The sample rate is not positive.
    """

    def __init__(self, sample_rate: int, settings: LimiterSettings) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.settings = settings
        self._ceiling_linear: float = exp(log(10.0) * settings.ceiling_dbfs / 20.0)
        ceiling_float32 = np.float32(self._ceiling_linear)
        if float(ceiling_float32) > self._ceiling_linear:
            ceiling_float32 = np.nextafter(ceiling_float32, np.float32(0.0))
        self._output_ceiling = float(ceiling_float32)
        self._threshold_linear: float = exp(log(10.0) * settings.threshold_db / 20.0)
        self._limiting_target: float = min(self._output_ceiling, self._threshold_linear)
        self._attack_coefficient = self._time_coefficient(settings.attack_seconds)
        self._release_coefficient = self._time_coefficient(settings.release_seconds)
        self._lookahead_frames = round(settings.lookahead_seconds * sample_rate)
        self._delay = np.zeros((max(1, self._lookahead_frames), 2), dtype=np.float64)
        self._envelope = np.zeros(2, dtype=np.float64)
        self._delay_index = 0
        self._channel_count: int | None = None
        self._last_analysis: LimiterAnalysis | None = None

    def process(self, samples: AudioSignal) -> AudioSignal:
        """Limit one float32 mono/stereo block and retain stream state.

        Args:
            samples: Non-empty mono ``(frames,)`` or channel-last
                ``(frames, 1)`` / ``(frames, 2)`` samples.

        Returns:
            Same-shape float32 audio whose sample peak does not exceed the
            configured ceiling.

        Raises:
            TypeError: Input dtype is not float32.
            ValueError: Input is empty, has an invalid channel shape, or its
                channel count changed without resetting state.
        """
        block = np.asarray(samples)
        frame_count, channel_count, layout = self._validated_block(block)
        if self._channel_count is not None and channel_count != self._channel_count:
            raise ValueError("channel count changed; call reset before reuse")
        if self._channel_count is None:
            self._channel_count = channel_count

        output = np.empty(block.shape, dtype=np.float32)
        input_peak = 0.0
        output_peak = 0.0
        total_reduction_db = 0.0
        maximum_reduction_db = 0.0
        linked = self.settings.stereo_linked and channel_count == 2

        for frame in range(frame_count):
            left = float(block[frame, 0] if block.ndim == 2 else block[frame])
            right = float(block[frame, 1]) if channel_count == 2 else 0.0
            absolute_left = abs(left)
            absolute_right = abs(right)
            if absolute_left > input_peak:
                input_peak = absolute_left
            if absolute_right > input_peak:
                input_peak = absolute_right

            if self.settings.bypass:
                delayed_left = left
                delayed_right = right
                left_gain = 1.0
                right_gain = 1.0
            else:
                if self._lookahead_frames > 0:
                    delayed_left = float(self._delay[self._delay_index, 0])
                    delayed_right = float(self._delay[self._delay_index, 1])
                    self._delay[self._delay_index, 0] = left
                    self._delay[self._delay_index, 1] = right
                    self._delay_index += 1
                    if self._delay_index == self._lookahead_frames:
                        self._delay_index = 0
                else:
                    delayed_left = left
                    delayed_right = right

                if linked:
                    detector_level = max(absolute_left, absolute_right)
                    envelope = self._update_envelope(0, detector_level)
                    left_gain = self._limiting_gain(envelope)
                    right_gain = left_gain
                else:
                    left_envelope = self._update_envelope(0, absolute_left)
                    left_gain = self._limiting_gain(left_envelope)
                    if channel_count == 2:
                        right_envelope = self._update_envelope(1, absolute_right)
                        right_gain = self._limiting_gain(right_envelope)
                    else:
                        right_gain = 1.0

            limited_left = delayed_left * left_gain
            limited_right = delayed_right * right_gain
            if linked:
                current_peak = max(abs(limited_left), abs(limited_right))
                safety_gain = (
                    self._output_ceiling / current_peak
                    if current_peak > self._output_ceiling
                    else 1.0
                )
                limited_left *= safety_gain
                limited_right *= safety_gain
                frame_reduction_db = self._gain_reduction_db(left_gain * safety_gain)
            else:
                left_safety_gain = 1.0
                right_safety_gain = 1.0
                if abs(limited_left) > self._output_ceiling:
                    left_safety_gain = self._output_ceiling / abs(limited_left)
                    limited_left *= left_safety_gain
                if channel_count == 2 and abs(limited_right) > self._output_ceiling:
                    right_safety_gain = self._output_ceiling / abs(limited_right)
                    limited_right *= right_safety_gain
                left_reduction_db = self._gain_reduction_db(
                    left_gain * left_safety_gain
                )
                right_reduction_db = (
                    self._gain_reduction_db(right_gain * right_safety_gain)
                    if channel_count == 2
                    else 0.0
                )
                frame_reduction_db = (
                    left_reduction_db + right_reduction_db
                ) / channel_count
                if right_reduction_db > maximum_reduction_db:
                    maximum_reduction_db = right_reduction_db

            if block.ndim == 1:
                output[frame] = limited_left
                frame_output_peak = abs(limited_left)
            elif channel_count == 1:
                output[frame, 0] = limited_left
                frame_output_peak = abs(limited_left)
            else:
                output[frame, 0] = limited_left
                output[frame, 1] = limited_right
                frame_output_peak = max(abs(limited_left), abs(limited_right))

            if frame_output_peak > output_peak:
                output_peak = frame_output_peak
            if frame_reduction_db > maximum_reduction_db:
                maximum_reduction_db = frame_reduction_db
            total_reduction_db += frame_reduction_db

        self._last_analysis = LimiterAnalysis(
            input_peak=input_peak,
            output_peak=output_peak,
            maximum_gain_reduction_db=maximum_reduction_db,
            mean_gain_reduction_db=total_reduction_db / frame_count,
            frames_processed=frame_count,
            channel_layout=layout,
        )
        return output

    def process_with_analysis(
        self, samples: AudioSignal
    ) -> tuple[AudioSignal, LimiterAnalysis]:
        """Process a block and return output with its limiter meter readings."""
        output = self.process(samples)
        analysis = self._last_analysis
        if analysis is None:
            raise RuntimeError("limiter did not produce block analysis")
        return output, analysis

    @property
    def last_analysis(self) -> LimiterAnalysis | None:
        """Return analysis from the most recent block, if available."""
        return self._last_analysis

    def reset(self) -> None:
        """Clear detector and lookahead state and start a fresh stream."""
        self._envelope.fill(0.0)
        self._delay.fill(0.0)
        self._delay_index = 0
        self._channel_count = None
        self._last_analysis = None

    def _time_coefficient(self, seconds: float | None) -> float:
        if seconds is None or seconds == 0.0:
            return 0.0
        return exp(-1.0 / (seconds * self.sample_rate))

    def _update_envelope(self, channel: int, level: float) -> float:
        coefficient = (
            self._attack_coefficient
            if level > self._envelope[channel]
            else self._release_coefficient
        )
        self._envelope[channel] = (
            coefficient * self._envelope[channel] + (1.0 - coefficient) * level
        )
        return float(self._envelope[channel])

    def _limiting_gain(self, envelope: float) -> float:
        if envelope <= self._threshold_linear:
            return 1.0
        gain = self._limiting_target / envelope
        return gain if gain < 1.0 else 1.0

    @staticmethod
    def _gain_reduction_db(gain: float) -> float:
        if gain <= 0.0:
            return float("inf")
        return -20.0 * log10(gain) if gain < 1.0 else 0.0

    @staticmethod
    def _validated_block(
        samples: np.ndarray,
    ) -> tuple[int, int, ChannelLayout]:
        if samples.dtype != np.dtype(np.float32):
            raise TypeError("Limiter input samples must have dtype float32")
        if not np.all(np.isfinite(samples)):
            raise ValueError("Limiter input samples must be finite")
        if samples.ndim == 0 or samples.shape[0] == 0:
            raise ValueError("Limiter input must contain at least one frame")
        if samples.ndim == 1:
            return samples.shape[0], 1, ChannelLayout.MONO
        if samples.ndim == 2 and samples.shape[1] == 1:
            return samples.shape[0], 1, ChannelLayout.MONO
        if samples.ndim == 2 and samples.shape[1] == 2:
            return samples.shape[0], 2, ChannelLayout.STEREO
        raise ValueError("Limiter input must contain one mono or two stereo channels")


__all__ = ["Limiter", "LimiterAnalysis", "LimiterSettings"]
