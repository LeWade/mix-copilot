"""Amplitude-based loudness measurements for float32 mono and stereo audio.

The analyzer reports sample peak, a provisional true peak, RMS, and linear
crest factor. Results aggregate all samples across all input channels. LUFS and
channel-weighted loudness are outside this module's scope.
"""

import numpy as np

from .types import AudioSignal, ChannelLayout, LoudnessAnalysis


class LoudnessAnalyzer:
    """Measure peak, true peak, RMS, and crest factor for audio samples.

    Inputs must be float32 arrays shaped ``(frames,)``, ``(frames, 1)``, or
    ``(frames, 2)``. Stereo metrics aggregate the samples from both channels.
    Silence returns zero for all metrics, including crest factor.
    """

    def analyze(self, samples: AudioSignal) -> LoudnessAnalysis:
        """Calculate all supported amplitude metrics in one analysis.

        Args:
            samples: Non-empty float32 mono or stereo samples.

        Returns:
            Aggregate sample peak, provisional true peak, RMS, linear crest
            factor, and the detected channel layout.

        Raises:
            TypeError: Samples do not use float32 dtype.
            ValueError: Samples are empty or their dimensions are not mono or
                stereo.
        """
        sample_array, channel_layout = self._validated_samples(samples)
        peak_value = self._peak_value(sample_array)
        rms_value = self._rms_value(sample_array)
        crest_value = peak_value / rms_value if rms_value > 0 else 0.0

        # TODO: Replace the sample-peak proxy with oversampling-based true peak.
        true_peak_value = peak_value

        return LoudnessAnalysis(
            peak=peak_value,
            true_peak=true_peak_value,
            rms=rms_value,
            crest_factor=crest_value,
            channel_layout=channel_layout,
        )

    def peak(self, samples: AudioSignal) -> float:
        """Return the maximum absolute sample value across all channels.

        Args:
            samples: Non-empty float32 mono or stereo samples.

        Returns:
            Aggregate sample peak in the input's numeric scale.
        """
        sample_array, _ = self._validated_samples(samples)
        return self._peak_value(sample_array)

    def true_peak(self, samples: AudioSignal) -> float:
        """Return the current sample-peak estimate for true peak.

        TODO: Oversampling is not implemented yet, so this method currently
        returns the same value as :meth:`peak`.
        """
        return self.peak(samples)

    def rms(self, samples: AudioSignal) -> float:
        """Return root-mean-square amplitude over all samples and channels.

        Args:
            samples: Non-empty float32 mono or stereo samples.

        Returns:
            Aggregate RMS amplitude in the input's numeric scale.
        """
        sample_array, _ = self._validated_samples(samples)
        return self._rms_value(sample_array)

    def crest_factor(self, samples: AudioSignal) -> float:
        """Return the linear ratio of sample peak to RMS amplitude.

        Silence has a crest factor of zero. The result is a unitless linear
        ratio, not a decibel value.

        Args:
            samples: Non-empty float32 mono or stereo samples.

        Returns:
            Aggregate linear crest factor across all channels.
        """
        sample_array, _ = self._validated_samples(samples)
        peak_value = self._peak_value(sample_array)
        rms_value = self._rms_value(sample_array)
        return peak_value / rms_value if rms_value > 0 else 0.0

    @staticmethod
    def _validated_samples(samples: AudioSignal) -> tuple[AudioSignal, ChannelLayout]:
        """Validate array dtype, dimensions, and channel count."""
        sample_array = np.asarray(samples)
        if sample_array.dtype != np.dtype(np.float32):
            raise TypeError("Loudness input samples must have dtype float32")
        if sample_array.ndim == 0 or sample_array.shape[0] == 0:
            raise ValueError("Loudness input must contain at least one frame")

        if sample_array.ndim == 1:
            return sample_array, ChannelLayout.MONO
        if sample_array.ndim == 2 and sample_array.shape[1] == 1:
            return sample_array, ChannelLayout.MONO
        if sample_array.ndim == 2 and sample_array.shape[1] == 2:
            return sample_array, ChannelLayout.STEREO
        raise ValueError("Loudness input must contain one mono or two stereo channels")

    @staticmethod
    def _peak_value(samples: AudioSignal) -> float:
        """Calculate absolute peak for already-validated samples."""
        return float(np.max(np.abs(samples)))

    @staticmethod
    def _rms_value(samples: AudioSignal) -> float:
        """Calculate RMS in float64 to reduce accumulation error."""
        square_mean = np.mean(np.square(samples, dtype=np.float64), dtype=np.float64)
        return float(np.sqrt(square_mean))


__all__ = ["LoudnessAnalyzer"]
