"""Offline and streaming FFT spectrum analysis for mono/stereo audio."""

from dataclasses import dataclass
from enum import Enum
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .fft import create_window
from .types import ChannelLayout, WindowFunction

SpectrumFloatArray = NDArray[np.float32] | NDArray[np.float64]
PeakBins = NDArray[np.int64]


class WindowType(Enum):
    """Window applied to each FFT frame."""

    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    RECTANGULAR = "rectangular"


class AveragingMode(Enum):
    """Magnitude averaging applied to analyzed frames."""

    NONE = "none"
    EXPONENTIAL = "exponential"


@dataclass(frozen=True, slots=True)
class SpectrumSettings:
    """Validated FFT and streaming configuration.

    ``smoothing_factor`` is the exponential-average alpha: zero freezes the
    first frame and one disables smoothing while retaining exponential mode.
    """

    fft_size: int
    hop_size: int
    sample_rate: int
    window_type: WindowType = WindowType.HANN
    averaging: AveragingMode = AveragingMode.NONE
    smoothing_factor: float = 0.5

    def __post_init__(self) -> None:
        if (
            not isinstance(self.fft_size, int)
            or isinstance(self.fft_size, bool)
            or not 256 <= self.fft_size <= 65_536
            or self.fft_size & (self.fft_size - 1) != 0
        ):
            raise ValueError("fft_size must be a power of two from 256 to 65536")
        if (
            not isinstance(self.hop_size, int)
            or isinstance(self.hop_size, bool)
            or not 1 <= self.hop_size <= self.fft_size
        ):
            raise ValueError("hop_size must be between 1 and fft_size")
        if (
            not isinstance(self.sample_rate, int)
            or isinstance(self.sample_rate, bool)
            or self.sample_rate <= 0
        ):
            raise ValueError("sample_rate must be a positive integer")
        if not isinstance(self.window_type, WindowType):
            raise TypeError("window_type must be a WindowType value")
        if not isinstance(self.averaging, AveragingMode):
            raise TypeError("averaging must be an AveragingMode value")
        if (
            not np.isfinite(self.smoothing_factor)
            or not 0.0 <= self.smoothing_factor <= 1.0
        ):
            raise ValueError("smoothing_factor must be between zero and one")


@dataclass(frozen=True, slots=True)
class SpectrumFrame:
    """One-sided spectrum result for one FFT frame.

    Frequencies use shape ``(bins,)``. Magnitude and phase use shape
    ``(bins, channels)``; peak-bin indices use shape ``(channels,)``. All
    floating arrays preserve input precision. ``magnitude_db`` floors zero
    magnitude at -240 dBFS.
    """

    frequencies: SpectrumFloatArray
    magnitude_linear: SpectrumFloatArray
    magnitude_db: SpectrumFloatArray
    phase: SpectrumFloatArray
    peak_bins: PeakBins


class SpectrumAnalyzer:
    """Perform exact-frame offline FFT analysis and overlapping stream analysis.

    ``analyze`` accepts exactly ``fft_size`` frames. ``process`` accepts
    arbitrary consecutive blocks and returns a tuple of complete FFT frames
    whenever enough samples are available. Frames advance by ``hop_size``;
    overlap is ``fft_size - hop_size``. Stream channel count and dtype remain
    fixed until :meth:`reset`.
    """

    def __init__(self, settings: SpectrumSettings) -> None:
        self.settings = settings
        self._window_function = {
            WindowType.HANN: WindowFunction.HANN,
            WindowType.HAMMING: WindowFunction.HAMMING,
            WindowType.BLACKMAN: WindowFunction.BLACKMAN,
            WindowType.RECTANGULAR: WindowFunction.RECTANGULAR,
        }[settings.window_type]
        self._window: NDArray[np.float32] = create_window(
            settings.fft_size, self._window_function
        )
        self._window_sum = float(np.sum(self._window, dtype=np.float64))
        self._stream_buffer: NDArray[np.float32] | NDArray[np.float64] | None = None
        self._stream_dtype: np.dtype[np.float32] | np.dtype[np.float64] | None = None
        self._channel_count: int | None = None
        self._average: SpectrumFloatArray | None = None

    def analyze(self, samples: SpectrumFloatArray) -> SpectrumFrame:
        """Analyze one exact-size frame without changing stream buffering.

        Exponential average state is shared with :meth:`process` and is updated
        when enabled.

        Args:
            samples: Float32 or float64 mono/stereo frames of length
                ``fft_size``.

        Returns:
            Frequencies, linear/dB magnitude, phase, and peak-bin indices.

        Raises:
            TypeError: Input dtype is not float32 or float64.
            ValueError: Frame length or channel layout is invalid.
        """
        frame, _ = self._validated_samples(samples)
        if frame.shape[0] != self.settings.fft_size:
            raise ValueError("offline spectrum input length must equal fft_size")
        return self._analyze_frame(frame)

    def process(self, samples: SpectrumFloatArray) -> tuple[SpectrumFrame, ...]:
        """Append a streaming block and return all newly available FFT frames.

        Args:
            samples: Non-empty float32 or float64 mono/stereo block.

        Returns:
            Zero or more analysis frames, in chronological order.

        Raises:
            TypeError: Input dtype changed during a stream or is unsupported.
            ValueError: Input is empty, has an invalid shape, or changes the
                number of channels before reset.
        """
        block, channel_layout = self._validated_samples(samples)
        channel_count = 1 if channel_layout is ChannelLayout.MONO else 2
        if self._channel_count is not None and channel_count != self._channel_count:
            raise ValueError("channel count changed; call reset before reuse")
        if self._stream_dtype is not None and block.dtype != self._stream_dtype:
            raise TypeError("sample dtype changed; call reset before reuse")
        if self._stream_buffer is None:
            self._stream_buffer = cast(
                SpectrumFloatArray,
                np.empty((0, channel_count), dtype=block.dtype),
            )
            self._stream_dtype = block.dtype
            self._channel_count = channel_count

        combined = cast(
            SpectrumFloatArray,
            np.concatenate((self._stream_buffer, block), axis=0),
        )
        frames: list[SpectrumFrame] = []
        offset = 0
        while offset + self.settings.fft_size <= combined.shape[0]:
            frames.append(
                self._analyze_frame(
                    combined[offset : offset + self.settings.fft_size, :]
                )
            )
            offset += self.settings.hop_size
        self._stream_buffer = cast(
            SpectrumFloatArray, np.array(combined[offset:, :], copy=True)
        )
        return tuple(frames)

    def reset(self) -> None:
        """Clear pending overlap samples, dtype/channel state, and averaging."""
        self._stream_buffer = None
        self._stream_dtype = None
        self._channel_count = None
        self._average = None

    def _analyze_frame(self, frame: SpectrumFloatArray) -> SpectrumFrame:
        dtype: type[np.float32] | type[np.float64] = (
            np.float32 if frame.dtype == np.dtype(np.float32) else np.float64
        )
        if frame.ndim == 1:
            channels = cast(SpectrumFloatArray, frame.reshape((-1, 1)))
        else:
            channels = frame
        if dtype is np.float32:
            channels_float32 = cast(NDArray[np.float32], channels)
            windowed = cast(
                SpectrumFloatArray,
                channels_float32 * self._window[:, np.newaxis],
            )
        else:
            channels_float64 = cast(NDArray[np.float64], channels)
            window_float64 = np.asarray(self._window, dtype=np.float64)
            windowed = cast(
                SpectrumFloatArray,
                channels_float64 * window_float64[:, np.newaxis],
            )
        coefficients = np.fft.rfft(windowed, axis=0)
        bin_count = self.settings.fft_size // 2 + 1
        magnitude = cast(
            SpectrumFloatArray,
            np.asarray(np.abs(coefficients) / self._window_sum, dtype=dtype),
        )
        if bin_count > 2:
            magnitude[1:-1, :] *= 2.0
        if self.settings.averaging is AveragingMode.EXPONENTIAL:
            if self._average is None or self._average.shape != magnitude.shape:
                self._average = magnitude.copy()
            else:
                factor = self.settings.smoothing_factor
                self._average = cast(
                    SpectrumFloatArray,
                    np.asarray(
                        factor * magnitude + (1.0 - factor) * self._average,
                        dtype=dtype,
                    ),
                )
            magnitude = self._average.copy()

        frequencies = cast(
            SpectrumFloatArray,
            np.asarray(
                np.fft.rfftfreq(
                    self.settings.fft_size, d=1.0 / self.settings.sample_rate
                ),
                dtype=dtype,
            ),
        )
        magnitude_db = cast(
            SpectrumFloatArray,
            np.asarray(20.0 * np.log10(np.maximum(magnitude, 1e-12)), dtype=dtype),
        )
        phase = cast(
            SpectrumFloatArray, np.asarray(np.angle(coefficients), dtype=dtype)
        )
        peak_bins = cast(
            PeakBins, np.asarray(np.argmax(magnitude, axis=0), dtype=np.int64)
        )
        return SpectrumFrame(
            frequencies=frequencies,
            magnitude_linear=magnitude,
            magnitude_db=magnitude_db,
            phase=phase,
            peak_bins=peak_bins,
        )

    @staticmethod
    def _validated_samples(
        samples: SpectrumFloatArray,
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], ChannelLayout]:
        array = np.asarray(samples)
        if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("spectrum input dtype must be float32 or float64")
        typed_array = cast(SpectrumFloatArray, array)
        if array.ndim == 0 or array.shape[0] == 0:
            raise ValueError("spectrum input must contain at least one frame")
        if array.ndim == 1:
            return cast(
                SpectrumFloatArray, typed_array.reshape((-1, 1))
            ), ChannelLayout.MONO
        if array.ndim == 2 and array.shape[1] == 1:
            return typed_array, ChannelLayout.MONO
        if array.ndim == 2 and array.shape[1] == 2:
            return typed_array, ChannelLayout.STEREO
        raise ValueError("spectrum input must contain one mono or two stereo channels")


__all__ = [
    "AveragingMode",
    "PeakBins",
    "SpectrumAnalyzer",
    "SpectrumFloatArray",
    "SpectrumFrame",
    "SpectrumSettings",
    "WindowType",
]
