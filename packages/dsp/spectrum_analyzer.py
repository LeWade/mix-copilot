"""Typed spectrum analysis built on the project's existing FFT engine.

``SpectrumAnalyzer`` delegates every transform to ``FFTEngine``. It does not
implement another FFT or alter the engine's one-sided real-spectrum convention.
All result arrays are the typed float32 frequency, magnitude, and phase values
declared in :mod:`dsp.types`. Arrays use a channel-last spectral shape
``(frequency_bins, channels)``.
"""

from .fft import FFTEngine
from .types import (
    AudioSignal,
    MagnitudeSpectrum,
    PhaseSpectrum,
    SpectrumAnalysis,
    WindowFunction,
)


class SpectrumAnalyzer:
    """Analyze mono and stereo audio using a reusable :class:`FFTEngine`.

    Any positive input frame count is accepted. For a transform size ``n``,
    the one-sided real spectrum contains ``n // 2 + 1`` frequency bins.
    """

    def __init__(self, fft_engine: FFTEngine | None = None) -> None:
        """Create an analyzer, optionally with an existing FFT engine.

        Args:
            fft_engine: Engine used for all transforms. A default engine is
                created when omitted.
        """
        self._fft_engine = fft_engine if fft_engine is not None else FFTEngine()

    def analyze(
        self,
        samples: AudioSignal,
        sample_rate: int,
        window: WindowFunction = WindowFunction.RECTANGULAR,
    ) -> SpectrumAnalysis:
        """Compute frequency bins, magnitude, and phase for mono or stereo.

        Args:
            samples: Float32 mono or stereo frames accepted by ``FFTEngine``.
            sample_rate: Positive sample rate in samples per second.
            window: Window applied by the FFT engine before analysis.

        Returns:
            A typed result with frequency bins shaped ``(bins,)`` and
            magnitude and phase shaped ``(bins, channels)``.

        Raises:
            TypeError: The sample dtype is not float32.
            ValueError: The sample rate is non-positive or the input shape is
                not valid mono or stereo audio.
        """
        spectrum = self._fft_engine.fft(samples, sample_rate, window)
        return SpectrumAnalysis(
            frequency_bins=spectrum.frequency_bins,
            magnitude=spectrum.magnitude,
            phase=spectrum.phase,
            sample_rate=spectrum.sample_rate,
            fft_size=spectrum.original_shape[0],
            channel_layout=spectrum.channel_layout,
            window=spectrum.window,
        )

    def analyze_magnitude(
        self,
        samples: AudioSignal,
        sample_rate: int,
        window: WindowFunction = WindowFunction.RECTANGULAR,
    ) -> MagnitudeSpectrum:
        """Return the float32 magnitude spectrum for mono or stereo audio.

        The result shape is ``(frequency_bins, channels)``. Stereo channels
        retain separate columns and are not combined.
        """
        return self.analyze(samples, sample_rate, window).magnitude

    def analyze_phase(
        self,
        samples: AudioSignal,
        sample_rate: int,
        window: WindowFunction = WindowFunction.RECTANGULAR,
    ) -> PhaseSpectrum:
        """Return the float32 phase spectrum in radians.

        The result shape is ``(frequency_bins, channels)``. Stereo channels
        retain separate columns and are not combined.
        """
        return self.analyze(samples, sample_rate, window).phase


__all__ = ["SpectrumAnalyzer"]
