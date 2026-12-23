"""Typed multi-band parametric EQ composed from filter design and processing."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .filter_processor import FilterProcessor
from .filters import FilterDesigner, FilterSpec, FilterType
from .types import AudioSignal


class EQBandType(Enum):
    """Parametric equalizer response types."""

    BELL = "bell"
    LOW_SHELF = "low_shelf"
    HIGH_SHELF = "high_shelf"
    LOW_PASS = "low_pass"
    HIGH_PASS = "high_pass"
    NOTCH = "notch"
    ALL_PASS = "all_pass"


@dataclass(frozen=True, slots=True)
class EQBand:
    """One parametric EQ band definition.

    ``frequency`` is the centre frequency for bell, notch, and all-pass bands,
    and the cutoff frequency for shelves and pass filters. ``gain_db`` affects
    bell and shelf filters; it is ignored by low-pass, high-pass, notch, and
    all-pass filters. ``q`` controls resonance or bandwidth.
    """

    type: EQBandType
    frequency: float
    gain_db: float = 0.0
    q: float = 0.7071067811865476
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.type, EQBandType):
            raise TypeError("type must be an EQBandType value")
        if not np.isfinite(self.frequency) or self.frequency <= 0:
            raise ValueError("frequency must be finite and positive")
        if not np.isfinite(self.gain_db):
            raise ValueError("gain_db must be finite")
        if not np.isfinite(self.q) or self.q <= 0:
            raise ValueError("q must be finite and positive")
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")


_FILTER_TYPE_BY_BAND: dict[EQBandType, FilterType] = {
    EQBandType.BELL: FilterType.BELL,
    EQBandType.LOW_SHELF: FilterType.LOW_SHELF,
    EQBandType.HIGH_SHELF: FilterType.HIGH_SHELF,
    EQBandType.LOW_PASS: FilterType.EQ_LOW_PASS,
    EQBandType.HIGH_PASS: FilterType.EQ_HIGH_PASS,
    EQBandType.NOTCH: FilterType.NOTCH,
    EQBandType.ALL_PASS: FilterType.ALL_PASS,
}


class ParametricEQ:
    """Apply an ordered cascade of parametric EQ bands to mono/stereo audio.

    Band coefficients come from ``FilterDesigner`` and audio processing/state
    comes from ``FilterProcessor``. Each enabled band has independent SOS
    state. Consecutive calls process streaming blocks; :meth:`reset` clears all
    band states. Empty or fully disabled band lists act as a typed pass-through.

    Args:
        sample_rate: Positive sample rate in Hz. Band frequencies must be below
            its Nyquist frequency.
        bands: Ordered EQ band definitions. Any number may be enabled.

    Raises:
        ValueError: The sample rate or a band's frequency is invalid for this
            equalizer.
    """

    def __init__(self, sample_rate: int, bands: Sequence[EQBand]) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.sample_rate = sample_rate
        self.bands = tuple(bands)
        designer = FilterDesigner()
        processors: list[FilterProcessor] = []
        for band in self.bands:
            if not isinstance(band, EQBand):
                raise TypeError("bands must contain EQBand values")
            if band.frequency >= sample_rate / 2:
                raise ValueError("band frequency must be below Nyquist")
            if not band.enabled:
                continue
            spec = FilterSpec(
                filter_type=_FILTER_TYPE_BY_BAND[band.type],
                sample_rate=sample_rate,
                cutoff_hz=band.frequency,
                order=2,
                gain_db=band.gain_db,
                q=band.q,
            )
            processors.append(FilterProcessor(designer.design(spec)))
        self._processors = tuple(processors)

    def process(self, samples: AudioSignal) -> AudioSignal:
        """Process a mono/stereo block through each enabled band in order.

        The filter state is retained between calls. Output shape and float32
        dtype match the input.

        Args:
            samples: Non-empty float32 mono ``(frames,)`` or channel-last
                ``(frames, 1)`` / ``(frames, 2)`` samples.

        Returns:
            EQ-processed float32 samples with the same shape as input.

        Raises:
            TypeError: Input dtype is not float32.
            ValueError: Input is empty or does not contain one or two channels.
            FilterStateError: An enabled band's channel layout changed before
                reset.
        """
        array = np.asarray(samples)
        self._validate_samples(array)
        if not self._processors:
            return np.array(array, dtype=np.float32, copy=True)

        result: AudioSignal = array
        for processor in self._processors:
            result = processor.process(result)
        return result

    def reset(self) -> None:
        """Clear the streaming state of every enabled band."""
        for processor in self._processors:
            processor.reset()

    @staticmethod
    def _validate_samples(samples: np.ndarray) -> None:
        if samples.dtype != np.dtype(np.float32):
            raise TypeError("Parametric EQ input samples must have dtype float32")
        if samples.ndim == 0 or samples.shape[0] == 0:
            raise ValueError("Parametric EQ input must contain at least one frame")
        if samples.ndim == 1:
            return
        if samples.ndim == 2 and samples.shape[1] in (1, 2):
            return
        raise ValueError("Parametric EQ input must contain one or two channels")


__all__ = ["EQBand", "EQBandType", "ParametricEQ"]
