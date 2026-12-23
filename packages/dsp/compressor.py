"""Stateful float32 mono/stereo dynamics compression."""

from dataclasses import dataclass
from enum import Enum
from math import exp, isfinite, log10, sqrt

import numpy as np

from .types import AudioSignal, ChannelLayout


class KneeType(Enum):
    """Compressor ratio transition shape around the threshold."""

    HARD = "hard"
    SOFT = "soft"


class DetectorMode(Enum):
    """Signal level detector used by the compressor gain computer."""

    PEAK = "peak"
    RMS = "rms"


@dataclass(frozen=True, slots=True)
class CompressorSettings:
    """Validated compressor parameters.

    Attack, release, and lookahead are in seconds. ``dry_wet_mix`` ranges from
    zero (dry) to one (fully compressed). A soft knee spans ``knee_width_db``
    symmetrically around ``threshold_db``. Makeup gain is applied to the wet
    path before mixing.
    """

    threshold_db: float = -18.0
    ratio: float = 4.0
    attack_seconds: float = 0.01
    release_seconds: float = 0.1
    makeup_gain_db: float = 0.0
    dry_wet_mix: float = 1.0
    knee: KneeType = KneeType.HARD
    detector_mode: DetectorMode = DetectorMode.PEAK
    stereo_linked: bool = True
    lookahead_seconds: float = 0.0
    bypass: bool = False
    knee_width_db: float = 6.0

    def __post_init__(self) -> None:
        if not isfinite(self.threshold_db):
            raise ValueError("threshold_db must be finite")
        if not isfinite(self.ratio) or self.ratio < 1.0:
            raise ValueError("ratio must be finite and at least 1")
        if not isfinite(self.attack_seconds) or self.attack_seconds < 0.0:
            raise ValueError("attack_seconds must be finite and non-negative")
        if not isfinite(self.release_seconds) or self.release_seconds < 0.0:
            raise ValueError("release_seconds must be finite and non-negative")
        if not isfinite(self.makeup_gain_db):
            raise ValueError("makeup_gain_db must be finite")
        if not isfinite(self.dry_wet_mix) or not 0.0 <= self.dry_wet_mix <= 1.0:
            raise ValueError("dry_wet_mix must be between zero and one")
        if not isinstance(self.knee, KneeType):
            raise TypeError("knee must be a KneeType value")
        if not isinstance(self.detector_mode, DetectorMode):
            raise TypeError("detector_mode must be a DetectorMode value")
        if not isinstance(self.stereo_linked, bool):
            raise TypeError("stereo_linked must be a bool")
        if not isfinite(self.lookahead_seconds) or self.lookahead_seconds < 0.0:
            raise ValueError("lookahead_seconds must be finite and non-negative")
        if not isinstance(self.bypass, bool):
            raise TypeError("bypass must be a bool")
        if not isfinite(self.knee_width_db) or self.knee_width_db <= 0.0:
            raise ValueError("knee_width_db must be finite and positive")


@dataclass(frozen=True, slots=True)
class CompressorAnalysis:
    """Input/output levels and gain reduction for one processed block.

    Peak and RMS are measured over all frames and channels in the block.
    Gain-reduction readings are non-negative dB values from the wet compressor
    path, before makeup gain and dry/wet mixing.
    """

    input_peak: float
    output_peak: float
    input_rms: float
    output_rms: float
    maximum_gain_reduction_db: float
    mean_gain_reduction_db: float
    frames_processed: int
    channel_layout: ChannelLayout


class Compressor:
    """Stateful compressor with linked stereo or independent dual-mono modes.

    Processing is causal and preserves detector state between calls. A
    lookahead ring buffer is preallocated when the compressor is constructed.
    One output block is allocated per call; no scratch arrays are allocated in
    the per-sample processing loop. The compressor does not hard-clip or clamp
    output samples, so float32 output may exceed unity when input or makeup
    gain requires additional headroom.

    Args:
        sample_rate: Positive sample rate in Hz.
        settings: Threshold, timing, detector, knee, routing, and gain options.

    Raises:
        ValueError: The sample rate is not positive.
    """

    def __init__(self, sample_rate: int, settings: CompressorSettings) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.settings = settings
        self._attack_coefficient = self._time_coefficient(settings.attack_seconds)
        self._release_coefficient = self._time_coefficient(settings.release_seconds)
        self._makeup_gain = 10.0 ** (settings.makeup_gain_db / 20.0)
        self._lookahead_frames = round(settings.lookahead_seconds * sample_rate)
        self._delay = np.zeros((max(1, self._lookahead_frames), 2), dtype=np.float64)
        self._envelope = np.zeros(2, dtype=np.float64)
        self._delay_index = 0
        self._channel_count: int | None = None
        self._last_analysis: CompressorAnalysis | None = None

    def process(self, samples: AudioSignal) -> AudioSignal:
        """Process a mono/stereo block, retaining detector and delay state.

        Args:
            samples: Non-empty float32 mono ``(frames,)`` or channel-last
                ``(frames, 1)`` / ``(frames, 2)`` samples.

        Returns:
            Float32 output with the same shape as the input.

        Raises:
            TypeError: Input dtype is not float32.
            ValueError: Input is empty or not mono/stereo.
            ValueError: Channel count changed without resetting state.
        """
        block = np.asarray(samples)
        frame_count, channel_count, layout = self._validated_block(block)
        if self._channel_count is not None and channel_count != self._channel_count:
            raise ValueError("channel count changed; call reset before reuse")
        if self._channel_count is None:
            self._channel_count = channel_count

        output = np.empty(block.shape, dtype=np.float32)
        if self.settings.bypass:
            output[...] = block
            input_peak = 0.0
            input_square_sum = 0.0
            for frame in range(frame_count):
                for channel in range(channel_count):
                    value = float(
                        block[frame, channel] if block.ndim == 2 else block[frame]
                    )
                    magnitude = abs(value)
                    if magnitude > input_peak:
                        input_peak = magnitude
                    input_square_sum += value * value
            self._last_analysis = CompressorAnalysis(
                input_peak=input_peak,
                output_peak=input_peak,
                input_rms=sqrt(input_square_sum / (frame_count * channel_count)),
                output_rms=sqrt(input_square_sum / (frame_count * channel_count)),
                maximum_gain_reduction_db=0.0,
                mean_gain_reduction_db=0.0,
                frames_processed=frame_count,
                channel_layout=layout,
            )
            return output

        input_square_sum = 0.0
        output_square_sum = 0.0
        input_peak = 0.0
        output_peak = 0.0
        total_gain_reduction = 0.0
        maximum_gain_reduction = 0.0
        linked = self.settings.stereo_linked and channel_count == 2
        dry_wet = self.settings.dry_wet_mix
        dry_mix = 1.0 - dry_wet

        for frame in range(frame_count):
            left = float(block[frame, 0] if block.ndim == 2 else block[frame])
            right = float(block[frame, 1]) if channel_count == 2 else 0.0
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
            absolute_left = abs(left)
            absolute_right = abs(right)
            if channel_count == 2:
                detector_level = (
                    max(absolute_left, absolute_right)
                    if self.settings.detector_mode is DetectorMode.PEAK
                    else sqrt((left * left + right * right) / 2.0)
                )
            else:
                detector_level = (
                    absolute_left
                    if self.settings.detector_mode is DetectorMode.PEAK
                    else absolute_left
                )

            if linked:
                envelope = self._update_envelope(0, detector_level)
                reduction_db = self._gain_reduction_db(envelope)
                gain = 10.0 ** (-reduction_db / 20.0) * self._makeup_gain
                wet_left = delayed_left * gain
                wet_right = delayed_right * gain
                frame_reduction = reduction_db
            else:
                left_envelope = self._update_envelope(0, absolute_left)
                left_reduction = self._gain_reduction_db(left_envelope)
                left_gain = 10.0 ** (-left_reduction / 20.0) * self._makeup_gain
                wet_left = delayed_left * left_gain
                frame_reduction = left_reduction
                if channel_count == 2:
                    right_envelope = self._update_envelope(1, absolute_right)
                    right_reduction = self._gain_reduction_db(right_envelope)
                    right_gain = 10.0 ** (-right_reduction / 20.0) * self._makeup_gain
                    wet_right = delayed_right * right_gain
                    frame_reduction = (left_reduction + right_reduction) / 2.0
                    if right_reduction > maximum_gain_reduction:
                        maximum_gain_reduction = right_reduction
                else:
                    wet_right = 0.0
                if left_reduction > maximum_gain_reduction:
                    maximum_gain_reduction = left_reduction

            dry_left = delayed_left if self._lookahead_frames > 0 else left
            out_left = dry_left * dry_mix + wet_left * dry_wet
            if channel_count == 2:
                dry_right = delayed_right if self._lookahead_frames > 0 else right
                out_right = dry_right * dry_mix + wet_right * dry_wet
                output[frame, 0] = out_left
                output[frame, 1] = out_right
                output_square_sum += out_left * out_left + out_right * out_right
                frame_input_peak = max(absolute_left, absolute_right)
                frame_output_peak = max(abs(out_left), abs(out_right))
            elif block.ndim == 1:
                output[frame] = out_left
                output_square_sum += out_left * out_left
                frame_input_peak = absolute_left
                frame_output_peak = abs(out_left)
            else:
                output[frame, 0] = out_left
                output_square_sum += out_left * out_left
                frame_input_peak = absolute_left
                frame_output_peak = abs(out_left)

            input_square_sum += left * left + right * right
            if frame_input_peak > input_peak:
                input_peak = frame_input_peak
            if frame_output_peak > output_peak:
                output_peak = frame_output_peak
            if frame_reduction > maximum_gain_reduction:
                maximum_gain_reduction = frame_reduction
            total_gain_reduction += frame_reduction

            if linked and reduction_db > maximum_gain_reduction:
                maximum_gain_reduction = reduction_db

        sample_count = frame_count * channel_count
        self._last_analysis = CompressorAnalysis(
            input_peak=input_peak,
            output_peak=output_peak,
            input_rms=sqrt(input_square_sum / sample_count),
            output_rms=sqrt(output_square_sum / sample_count),
            maximum_gain_reduction_db=maximum_gain_reduction,
            mean_gain_reduction_db=total_gain_reduction / frame_count,
            frames_processed=frame_count,
            channel_layout=layout,
        )
        return output

    def process_with_analysis(
        self, samples: AudioSignal
    ) -> tuple[AudioSignal, CompressorAnalysis]:
        """Process a block and return its output and level analysis."""
        output = self.process(samples)
        analysis = self._last_analysis
        if analysis is None:
            raise RuntimeError("compressor did not produce block analysis")
        return output, analysis

    @property
    def last_analysis(self) -> CompressorAnalysis | None:
        """Return analysis from the most recent processing block, if available."""
        return self._last_analysis

    def reset(self) -> None:
        """Clear detector and lookahead state, starting a fresh stream."""
        self._envelope.fill(0.0)
        self._delay.fill(0.0)
        self._delay_index = 0
        self._channel_count = None
        self._last_analysis = None

    def _time_coefficient(self, seconds: float) -> float:
        if seconds == 0.0:
            return 0.0
        return exp(-1.0 / (seconds * self.sample_rate))

    def _update_envelope(self, channel: int, level: float) -> float:
        coefficient = (
            self._attack_coefficient
            if level > self._envelope[channel]
            else self._release_coefficient
        )
        if self.settings.detector_mode is DetectorMode.RMS:
            squared = level * level
            self._envelope[channel] = (
                coefficient * self._envelope[channel] + (1.0 - coefficient) * squared
            )
            return sqrt(self._envelope[channel])
        self._envelope[channel] = (
            coefficient * self._envelope[channel] + (1.0 - coefficient) * level
        )
        return float(self._envelope[channel])

    def _gain_reduction_db(self, level: float) -> float:
        if level <= 0.0:
            return 0.0
        level_db = 20.0 * log10(level)
        threshold_db = self.settings.threshold_db
        if self.settings.knee is KneeType.HARD:
            if level_db <= threshold_db:
                return 0.0
            return (level_db - threshold_db) * (1.0 - 1.0 / self.settings.ratio)

        half_knee = self.settings.knee_width_db / 2.0
        lower = threshold_db - half_knee
        upper = threshold_db + half_knee
        if level_db <= lower:
            return 0.0
        ratio_term = 1.0 - 1.0 / self.settings.ratio
        if level_db >= upper:
            return ratio_term * (level_db - threshold_db)
        distance = level_db - lower
        return ratio_term * distance * distance / (2.0 * self.settings.knee_width_db)

    @staticmethod
    def _validated_block(
        samples: np.ndarray,
    ) -> tuple[int, int, ChannelLayout]:
        if samples.dtype != np.dtype(np.float32):
            raise TypeError("Compressor input samples must have dtype float32")
        if samples.ndim == 0 or samples.shape[0] == 0:
            raise ValueError("Compressor input must contain at least one frame")
        if samples.ndim == 1:
            return samples.shape[0], 1, ChannelLayout.MONO
        if samples.ndim == 2 and samples.shape[1] == 1:
            return samples.shape[0], 1, ChannelLayout.MONO
        if samples.ndim == 2 and samples.shape[1] == 2:
            return samples.shape[0], 2, ChannelLayout.STEREO
        raise ValueError(
            "Compressor input must contain one mono or two stereo channels"
        )


__all__ = [
    "Compressor",
    "CompressorAnalysis",
    "CompressorSettings",
    "DetectorMode",
    "KneeType",
]
