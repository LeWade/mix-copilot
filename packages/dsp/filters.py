"""Butterworth filters for mono and stereo float32 audio using SciPy signal."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from scipy import signal

from .types import AudioSignal, ChannelLayout, FilterCoefficients


class FilterType(Enum):
    """Supported Butterworth response types."""

    LOW_PASS = "lowpass"
    HIGH_PASS = "highpass"
    BAND_PASS = "bandpass"


class FilterError(Exception):
    """Base exception for filter design and application errors."""


class InvalidFilterSpecError(FilterError, ValueError):
    """Raised when filter kind, order, sample rate, or cutoff is invalid."""


class FilterApplicationError(FilterError):
    """Raised when a valid filter cannot be applied to an input signal."""


@dataclass(frozen=True, slots=True)
class FilterSpec:
    """Butterworth filter configuration.

    ``cutoff_hz`` is a scalar for low-pass and high-pass filters, and a
    ``(low_hz, high_hz)`` tuple for band-pass filters. The cutoff frequencies
    must lie strictly inside the Nyquist interval for ``sample_rate``.
    """

    filter_type: FilterType
    sample_rate: int
    cutoff_hz: float | tuple[float, float]
    order: int = 4

    def __post_init__(self) -> None:
        """Reject invalid parameters before the filter is designed."""
        if not isinstance(self.filter_type, FilterType):
            raise InvalidFilterSpecError("filter_type must be a FilterType value")
        if self.sample_rate <= 0:
            raise InvalidFilterSpecError("sample_rate must be positive")
        if self.order <= 0:
            raise InvalidFilterSpecError("order must be a positive integer")

        nyquist = self.sample_rate / 2
        if self.filter_type is FilterType.BAND_PASS:
            if not isinstance(self.cutoff_hz, tuple) or len(self.cutoff_hz) != 2:
                raise InvalidFilterSpecError(
                    "band-pass cutoff_hz must be a (low_hz, high_hz) tuple"
                )
            low_hz, high_hz = self.cutoff_hz
            if not 0 < low_hz < high_hz < nyquist:
                raise InvalidFilterSpecError(
                    "band-pass cutoffs must satisfy 0 < low_hz < high_hz < Nyquist"
                )
        else:
            if isinstance(self.cutoff_hz, tuple):
                raise InvalidFilterSpecError(
                    "low-pass and high-pass cutoff_hz must be a single frequency"
                )
            if not 0 < self.cutoff_hz < nyquist:
                raise InvalidFilterSpecError(
                    "cutoff_hz must be strictly between zero and Nyquist"
                )


class FilterDesigner:
    """Design and apply Butterworth low-pass, high-pass, and band-pass filters.

    Filters are represented as second-order sections for numerical stability.
    Application uses zero-phase forward-backward filtering along the frames
    axis, independently for each channel.
    """

    def design(self, spec: FilterSpec) -> FilterCoefficients:
        """Design a Butterworth filter and return second-order sections.

        Args:
            spec: Validated filter kind, rate, cutoff, and order.

        Returns:
            Float64 second-order-section coefficients suitable for SciPy's
            ``sosfiltfilt``.

        Raises:
            InvalidFilterSpecError: SciPy rejects the supplied filter spec.
        """
        nyquist = spec.sample_rate / 2
        if isinstance(spec.cutoff_hz, tuple):
            low_hz, high_hz = spec.cutoff_hz
            normalized_cutoff: float | tuple[float, float] = (
                low_hz / nyquist,
                high_hz / nyquist,
            )
        else:
            normalized_cutoff = spec.cutoff_hz / nyquist

        try:
            sections = signal.butter(
                spec.order,
                normalized_cutoff,
                btype=spec.filter_type.value,
                output="sos",
            )
        except (TypeError, ValueError) as exc:
            raise InvalidFilterSpecError("Unable to design Butterworth filter") from exc
        return np.asarray(sections, dtype=np.float64)

    def apply(self, samples: AudioSignal, spec: FilterSpec) -> AudioSignal:
        """Filter mono or stereo samples while preserving their original shape.

        Args:
            samples: Non-empty float32 samples shaped ``(frames,)``,
                ``(frames, 1)``, or ``(frames, 2)``.
            spec: Butterworth filter configuration with a positive sample rate.

        Returns:
            Filtered float32 samples with the same shape as ``samples``.

        Raises:
            TypeError: Samples do not use float32 dtype.
            ValueError: The sample layout is not mono or stereo.
            InvalidFilterSpecError: Filter parameters are invalid.
            FilterApplicationError: The signal is too short or SciPy fails to
                apply the designed filter.
        """
        sample_array, _ = self._validated_samples(samples)
        sections = self.design(spec)
        try:
            filtered = signal.sosfiltfilt(sections, sample_array, axis=0)
        except (TypeError, ValueError) as exc:
            raise FilterApplicationError(
                "Unable to apply filter; input may be too short for "
                "zero-phase filtering"
            ) from exc
        return np.asarray(filtered, dtype=np.float32).reshape(sample_array.shape)

    @staticmethod
    def _validated_samples(samples: AudioSignal) -> tuple[AudioSignal, ChannelLayout]:
        """Validate dtype and mono/stereo frame layout."""
        sample_array = np.asarray(samples)
        if sample_array.dtype != np.dtype(np.float32):
            raise TypeError("Filter input samples must have dtype float32")
        if sample_array.ndim == 0 or sample_array.shape[0] == 0:
            raise ValueError("Filter input must contain at least one frame")
        if sample_array.ndim == 1:
            return sample_array, ChannelLayout.MONO
        if sample_array.ndim == 2 and sample_array.shape[1] == 1:
            return sample_array, ChannelLayout.MONO
        if sample_array.ndim == 2 and sample_array.shape[1] == 2:
            return sample_array, ChannelLayout.STEREO
        raise ValueError("Filter input must contain one mono or two stereo channels")


__all__ = [
    "FilterApplicationError",
    "FilterDesigner",
    "FilterError",
    "FilterSpec",
    "FilterType",
    "InvalidFilterSpecError",
]
