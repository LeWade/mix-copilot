"""One-sided real FFT engine for mono and stereo float32 audio.

The engine applies one of the project window functions, computes a real FFT,
and returns a documented :class:`dsp.Spectrum` value. The inverse method uses
the stored coefficients and original shape to reconstruct the transformed
signal. A rectangular window is lossless; non-rectangular windows intentionally
return a windowed signal because windowing removes information at attenuated
samples.

No audio loading, resampling, analysis, or DSP beyond windowing and Fourier
transforms is performed here.
"""

import numpy as np

from .types import (
    AudioSignal,
    ChannelLayout,
    Spectrum,
    WindowFunction,
    WindowSamples,
)


def create_window(length: int, function: WindowFunction) -> WindowSamples:
    """Return float32 coefficients for a named window function.

    Args:
        length: Number of time-domain samples; must be positive.
        function: Hann, Hamming, Blackman, or rectangular window selector.

    Returns:
        A one-dimensional float32 array with ``length`` coefficients.

    Raises:
        ValueError: ``length`` is not positive.
    """
    if length <= 0:
        raise ValueError("Window length must be positive")

    if function is WindowFunction.HANN:
        coefficients = np.hanning(length)
    elif function is WindowFunction.HAMMING:
        coefficients = np.hamming(length)
    elif function is WindowFunction.BLACKMAN:
        coefficients = np.blackman(length)
    else:
        coefficients = np.ones(length, dtype=np.float32)

    return np.asarray(coefficients, dtype=np.float32)


class FFTEngine:
    """Compute and invert one-sided real FFTs of mono or stereo audio.

    Inputs must be float32 arrays shaped ``(frames,)``, ``(frames, 1)``, or
    ``(frames, 2)``. The original shape is preserved by :meth:`ifft`.
    """

    def fft(
        self,
        samples: AudioSignal,
        sample_rate: int,
        window: WindowFunction = WindowFunction.RECTANGULAR,
    ) -> Spectrum:
        """Apply a window and compute the one-sided real FFT.

        Args:
            samples: Mono or stereo float32 samples. Stereo uses channel-last
                shape ``(frames, 2)``; mono may be one-dimensional or one-column.
            sample_rate: Positive sample rate in samples per second.
            window: Window function to apply before transformation. Rectangular
                is the default and preserves exact FFT/IFFT round trips.

        Returns:
            A ``Spectrum`` containing float32 frequency, magnitude, and phase
            arrays, complex64 FFT coefficients, source shape, rate, window, and
            channel layout. Spectral arrays use shape ``(bins, channels)``.

        Raises:
            TypeError: Samples do not use float32 dtype.
            ValueError: The rate is not positive, samples are empty, or their
                dimensions do not represent mono or stereo audio.
        """
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")

        sample_array = np.asarray(samples)
        if sample_array.dtype != np.dtype(np.float32):
            raise TypeError("FFT input samples must have dtype float32")
        if sample_array.ndim == 0 or sample_array.shape[0] == 0:
            raise ValueError("FFT input must contain at least one frame")

        if sample_array.ndim == 1:
            channel_layout = ChannelLayout.MONO
            channel_array = sample_array.reshape((-1, 1))
        elif sample_array.ndim == 2 and sample_array.shape[1] == 1:
            channel_layout = ChannelLayout.MONO
            channel_array = sample_array
        elif sample_array.ndim == 2 and sample_array.shape[1] == 2:
            channel_layout = ChannelLayout.STEREO
            channel_array = sample_array
        else:
            raise ValueError("FFT input must contain one mono or two stereo channels")

        frame_count = channel_array.shape[0]
        window_values = create_window(frame_count, window)
        windowed_samples = channel_array * window_values[:, np.newaxis]
        coefficients = np.asarray(
            np.fft.rfft(windowed_samples, axis=0),
            dtype=np.complex64,
        )
        frequency_bins = np.asarray(
            np.fft.rfftfreq(frame_count, d=1.0 / sample_rate),
            dtype=np.float32,
        )
        magnitude = np.asarray(np.abs(coefficients), dtype=np.float32)
        phase = np.asarray(np.angle(coefficients), dtype=np.float32)

        return Spectrum(
            frequency_bins=frequency_bins,
            coefficients=coefficients,
            magnitude=magnitude,
            phase=phase,
            sample_rate=sample_rate,
            window=window,
            channel_layout=channel_layout,
            original_shape=tuple(sample_array.shape),
        )

    def ifft(self, spectrum: Spectrum) -> AudioSignal:
        """Reconstruct the windowed signal from a real FFT spectrum.

        A spectrum made with the rectangular window reconstructs the original
        samples within float32 precision. A non-rectangular window produces the
        windowed samples because attenuated values cannot be recovered exactly.

        Args:
            spectrum: Spectrum returned by :meth:`fft`.

        Returns:
            Float32 mono or stereo samples with the shape recorded in the
            spectrum.

        Raises:
            ValueError: The spectrum metadata or coefficient dimensions are
                inconsistent.
        """
        if not spectrum.original_shape or spectrum.original_shape[0] <= 0:
            raise ValueError("Spectrum must describe at least one input frame")

        frame_count = spectrum.original_shape[0]
        expected_bins = frame_count // 2 + 1
        if spectrum.channel_layout is ChannelLayout.MONO:
            expected_channels = 1
            valid_shape = len(spectrum.original_shape) == 1 or (
                len(spectrum.original_shape) == 2 and spectrum.original_shape[1] == 1
            )
        elif spectrum.channel_layout is ChannelLayout.STEREO:
            expected_channels = 2
            valid_shape = (
                len(spectrum.original_shape) == 2 and spectrum.original_shape[1] == 2
            )
        else:
            raise ValueError("FFT spectra support mono and stereo layouts only")
        if not valid_shape:
            raise ValueError("Spectrum shape does not match its channel layout")
        if spectrum.coefficients.shape != (expected_bins, expected_channels):
            raise ValueError("Spectrum coefficient shape does not match its metadata")
        if spectrum.sample_rate <= 0:
            raise ValueError("Spectrum sample rate must be positive")

        channel_samples = np.asarray(
            np.fft.irfft(spectrum.coefficients, n=frame_count, axis=0),
            dtype=np.float32,
        )
        return channel_samples.reshape(spectrum.original_shape)


__all__ = ["FFTEngine", "create_window"]
