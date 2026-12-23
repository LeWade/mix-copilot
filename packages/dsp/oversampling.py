"""Stateful polyphase FIR oversampling for mono and stereo audio."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from scipy import signal

OversampledAudio = NDArray[np.float32] | NDArray[np.float64]


class _FIRDesigner(Protocol):
    """Typed view of SciPy FIR helpers missing from its stubs."""

    def firwin(
        self,
        numtaps: int,
        *,
        cutoff: float,
        window: tuple[str, float],
        scale: bool,
    ) -> NDArray[np.float64]: ...

    def minimum_phase(
        self, h: NDArray[np.float64], *, method: str, half: bool
    ) -> NDArray[np.float64]: ...


class OversamplingFactor(IntEnum):
    """Supported integer oversampling ratios."""

    X1 = 1
    X2 = 2
    X4 = 4
    X8 = 8


@dataclass(frozen=True, slots=True)
class OversamplingSettings:
    """FIR configuration for polyphase interpolation and decimation.

    ``filter_length`` is the number of taps in each high-rate FIR filter and
    must be odd so the linear-phase delay is an integer number of high-rate
    samples. ``minimum_phase`` selects a minimum-phase FIR derived from the
    same low-pass prototype; otherwise the filter has linear phase.
    """

    factor: OversamplingFactor | int
    filter_length: int = 65
    minimum_phase: bool = False
    compensate_latency: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.factor, bool):
            raise ValueError("factor must be 1x, 2x, 4x, or 8x")
        if not isinstance(self.factor, OversamplingFactor):
            try:
                object.__setattr__(self, "factor", OversamplingFactor(self.factor))
            except (TypeError, ValueError) as error:
                raise ValueError("factor must be 1x, 2x, 4x, or 8x") from error
        if (
            not isinstance(self.filter_length, int)
            or isinstance(self.filter_length, bool)
            or self.filter_length < 7
            or self.filter_length > 1023
            or self.filter_length % 2 == 0
        ):
            raise ValueError("filter_length must be an odd integer from 7 to 1023")
        if not isinstance(self.minimum_phase, bool):
            raise TypeError("minimum_phase must be a bool")
        if not isinstance(self.compensate_latency, bool):
            raise TypeError("compensate_latency must be a bool")


@dataclass(frozen=True, slots=True)
class OversamplingResult:
    """One processed signal plus its high-rate representation and latency.

    ``samples`` is the decimated, original-rate signal. ``oversampled_samples``
    is the interpolated high-rate signal. Both preserve the input dtype and
    channel count. With offline latency compensation enabled, ``samples`` is
    shifted to align with the input and zero-padded at the end.
    """

    samples: OversampledAudio
    oversampled_samples: OversampledAudio
    latency_samples: int
    effective_factor: OversamplingFactor
    processing_delay: int


class OversamplingEngine:
    """Interpolate and decimate audio using stateful polyphase FIR filters.

    The interpolator suppresses imaging and the decimator suppresses aliases.
    The same symmetric low-pass prototype is used at both stages, producing a
    linear-phase round trip unless ``minimum_phase`` was requested. ``process``
    resets state and processes a complete signal; ``process_block`` preserves
    both FIR delay lines between calls.
    """

    def __init__(self, settings: OversamplingSettings) -> None:
        self.settings = settings
        factor = int(settings.factor)
        if factor == 1:
            prototype = np.asarray([1.0], dtype=np.float64)
        else:
            fir_designer = cast(_FIRDesigner, signal)
            prototype = np.asarray(
                fir_designer.firwin(
                    settings.filter_length,
                    cutoff=1.0 / factor,
                    window=("kaiser", 8.6),
                    scale=True,
                ),
                dtype=np.float64,
            )
            if settings.minimum_phase:
                prototype = np.asarray(
                    fir_designer.minimum_phase(
                        prototype, method="homomorphic", half=False
                    ),
                    dtype=np.float64,
                )
        self._interpolation_filter = prototype * factor
        self._decimation_filter = prototype
        phases = tuple(
            self._interpolation_filter[phase::factor] for phase in range(factor)
        )
        phase_length = max(len(phase) for phase in phases)
        self._interpolation_phases = tuple(
            np.pad(phase, (0, phase_length - len(phase))) for phase in phases
        )
        self._input_history: NDArray[np.float64] | None = None
        self._high_rate_history: NDArray[np.float64] | None = None
        self._channel_count: int | None = None
        self._dtype: np.dtype[np.float32] | np.dtype[np.float64] | None = None

    @property
    def _latency(self) -> int:
        if self.settings.factor is OversamplingFactor.X1:
            return 0
        return int(round((self.settings.filter_length - 1) / int(self.settings.factor)))

    def process(self, samples: OversampledAudio) -> OversamplingResult:
        """Process a complete signal and reset stream state first."""
        self.reset()
        result = self.process_block(samples)
        if self.settings.compensate_latency and self._latency > 0:
            compensated = _shift_left(result.samples, self._latency)
            result = OversamplingResult(
                samples=compensated,
                oversampled_samples=result.oversampled_samples,
                latency_samples=0,
                effective_factor=result.effective_factor,
                processing_delay=result.processing_delay,
            )
        return result

    def process_block(self, samples: OversampledAudio) -> OversamplingResult:
        """Process a consecutive block while retaining both FIR states.

        Streaming results expose the FIR delay in ``latency_samples`` and
        ``processing_delay``. Offline ``process`` can compensate that delay.
        """
        block, channels = self._validate(samples)
        if self._channel_count is not None and channels != self._channel_count:
            raise ValueError("channel count changed; call reset before reuse")
        if self._dtype is not None and block.dtype != self._dtype:
            raise TypeError("sample dtype changed; call reset before reuse")
        self._channel_count = channels
        self._dtype = block.dtype
        if self.settings.factor is OversamplingFactor.X1:
            return OversamplingResult(
                samples=block.copy(),
                oversampled_samples=block.copy(),
                latency_samples=0,
                effective_factor=OversamplingFactor(int(self.settings.factor)),
                processing_delay=0,
            )

        values = block.reshape((-1, 1)) if block.ndim == 1 else block
        factor = int(self.settings.factor)
        high_rate = np.empty((values.shape[0] * factor, channels), dtype=np.float64)
        downsampled = np.empty((values.shape[0], channels), dtype=np.float64)
        if self._input_history is None:
            history_length = max(len(phase) for phase in self._interpolation_phases)
            self._input_history = np.zeros((history_length, channels), dtype=np.float64)
            self._high_rate_history = np.zeros(
                (self._decimation_filter.size, channels), dtype=np.float64
            )
        high_history = self._high_rate_history
        input_history = self._input_history
        if high_history is None or input_history is None:
            raise RuntimeError("oversampling delay lines were not initialized")

        frame_out = 0
        for frame_index, frame in enumerate(values):
            input_history[:-1] = input_history[1:]
            input_history[-1] = frame
            for phase_index, phase_coefficients in enumerate(
                self._interpolation_phases
            ):
                interpolated = input_history[::-1].T @ phase_coefficients
                high_rate[frame_out, :] = interpolated
                high_history[:-1] = high_history[1:]
                high_history[-1] = interpolated
                if phase_index == 0:
                    downsampled[frame_index, :] = (
                        high_history[::-1].T @ self._decimation_filter
                    )
                frame_out += 1

        output = downsampled.reshape(block.shape) if block.ndim == 1 else downsampled
        high_shape = (high_rate.shape[0],) if block.ndim == 1 else high_rate.shape
        return OversamplingResult(
            samples=cast(OversampledAudio, np.asarray(output, dtype=block.dtype)),
            oversampled_samples=cast(
                OversampledAudio,
                np.asarray(high_rate.reshape(high_shape), dtype=block.dtype),
            ),
            latency_samples=self._latency,
            effective_factor=OversamplingFactor(int(self.settings.factor)),
            processing_delay=self._latency,
        )

    def reset(self) -> None:
        """Clear channel/dtype locks and interpolation/decimation histories."""
        self._input_history = None
        self._high_rate_history = None
        self._channel_count = None
        self._dtype = None

    @staticmethod
    def _validate(samples: OversampledAudio) -> tuple[OversampledAudio, int]:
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
        return samples, channels


def _shift_left(samples: OversampledAudio, count: int) -> OversampledAudio:
    output = np.zeros_like(samples)
    if samples.ndim == 1:
        output[:-count] = samples[count:]
    else:
        output[:-count, :] = samples[count:, :]
    return output


__all__ = [
    "OversamplingEngine",
    "OversamplingFactor",
    "OversamplingResult",
    "OversamplingSettings",
]
