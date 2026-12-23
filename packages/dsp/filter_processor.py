"""Stateful mono/stereo IIR filtering for offline and streaming audio."""

from typing import Protocol, cast

import numpy as np

from scipy import signal

from .types import AudioSignal, FilterCoefficients


class FilterProcessorError(ValueError):
    """Base error for invalid IIR processor configuration or state."""


class InvalidFilterCoefficientsError(FilterProcessorError):
    """Raised when SOS coefficients are malformed or numerically unstable."""


class FilterStateError(FilterProcessorError):
    """Raised when the input channel count changes before processor reset."""


class _ScipySOSFilter(Protocol):
    """Typed view of SciPy's filtering routine missing from installed stubs."""

    def sosfilt(
        self,
        sos: np.ndarray,
        samples: np.ndarray,
        axis: int,
        zi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class FilterProcessor:
    """Apply stable SOS IIR coefficients while retaining state across blocks.

    Coefficients use SciPy's second-order-section layout
    ``(sections, 6)``: ``b0, b1, b2, a0, a1, a2`` per section. The processor
    uses causal filtering. Call :meth:`process` once for a complete offline
    signal or repeatedly for consecutive streaming blocks. Blocks must retain
    the same mono/stereo channel count until :meth:`reset` is called.

    Args:
        coefficients: Finite, stable float64 SOS coefficients, such as those
            returned by ``FilterDesigner.design``.

    Raises:
        InvalidFilterCoefficientsError: Coefficients have an invalid shape,
            non-finite values, zero ``a0``, or an unstable section.
    """

    def __init__(self, coefficients: FilterCoefficients) -> None:
        sections = np.asarray(coefficients, dtype=np.float64)
        if sections.ndim != 2 or sections.shape[0] == 0 or sections.shape[1] != 6:
            raise InvalidFilterCoefficientsError(
                "IIR coefficients must have shape (sections, 6)"
            )
        if not np.all(np.isfinite(sections)):
            raise InvalidFilterCoefficientsError("IIR coefficients must be finite")
        if np.any(sections[:, 3] == 0.0):
            raise InvalidFilterCoefficientsError(
                "IIR section a0 coefficients must be non-zero"
            )

        normalized = sections / sections[:, 3, np.newaxis]
        for section in normalized:
            poles = np.roots(section[3:])
            if np.any(np.abs(poles) >= 1.0):
                raise InvalidFilterCoefficientsError(
                    "IIR sections must have all poles inside the unit circle"
                )

        self._coefficients = normalized.copy()
        self._state: np.ndarray | None = None
        self._channel_count: int | None = None

    def process(self, samples: AudioSignal) -> AudioSignal:
        """Filter one mono or stereo block and retain the resulting state.

        Args:
            samples: Non-empty float32 mono ``(frames,)`` or channel-last
                ``(frames, 1)`` / ``(frames, 2)`` block.

        Returns:
            Causally filtered float32 samples with the same shape as input.

        Raises:
            TypeError: Input dtype is not float32.
            ValueError: Input is empty or not mono/stereo.
            FilterStateError: Channel count changed without resetting state.
        """
        block = np.asarray(samples)
        if block.dtype != np.dtype(np.float32):
            raise TypeError("Filter processor input samples must have dtype float32")
        if block.ndim == 0 or block.shape[0] == 0:
            raise ValueError("Filter processor input must contain at least one frame")
        if block.ndim == 1:
            channel_count = 1
            channel_block = block.reshape(-1, 1)
        elif block.ndim == 2 and block.shape[1] in (1, 2):
            channel_count = block.shape[1]
            channel_block = block
        else:
            raise ValueError("Filter processor input must contain one or two channels")

        if self._channel_count is not None and channel_count != self._channel_count:
            raise FilterStateError(
                "Input channel count changed; call reset before reuse"
            )
        if self._state is None:
            self._state = np.zeros(
                (self._coefficients.shape[0], 2, channel_count), dtype=np.float64
            )
            self._channel_count = channel_count

        scipy_filter = cast(_ScipySOSFilter, signal)
        filtered, self._state = scipy_filter.sosfilt(
            self._coefficients,
            np.asarray(channel_block, dtype=np.float64),
            axis=0,
            zi=self._state,
        )
        return np.asarray(filtered, dtype=np.float32).reshape(block.shape)

    def process_offline(self, samples: AudioSignal) -> AudioSignal:
        """Reset to zero state and process a complete offline signal.

        The result is the same causal filter used by streaming :meth:`process`.
        Call this method to start a new independent offline signal.
        """
        self.reset()
        return self.process(samples)

    def reset(self) -> None:
        """Clear filter delay state so the next block starts a new signal."""
        self._state = None
        self._channel_count = None


__all__ = [
    "FilterProcessor",
    "FilterProcessorError",
    "FilterStateError",
    "InvalidFilterCoefficientsError",
]
