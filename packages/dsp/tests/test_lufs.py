"""Reference and contract tests for BS.1770 LUFS analysis."""

import numpy as np
import pytest

from dsp import ChannelLayout, LUFSAnalysis, LUFSAnalyzer


def _tone(
    sample_rate: int, duration: float = 4.0, amplitude: float = 1.0
) -> np.ndarray:
    frame_count = round(sample_rate * duration)
    times = np.arange(frame_count, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2.0 * np.pi * 997.0 * times)).astype(np.float32)


@pytest.mark.parametrize("sample_rate", [44_100, 48_000, 88_200, 96_000])
def test_997_hz_full_scale_tone_matches_bs1770_reference(sample_rate: int) -> None:
    """BS.1770 maps a 0 dBFS 997 Hz left-channel tone to about -3.01 LUFS."""
    result = LUFSAnalyzer().analyze(_tone(sample_rate), sample_rate)

    assert isinstance(result, LUFSAnalysis)
    assert result.integrated_lufs == pytest.approx(-3.01, abs=0.1)
    assert result.short_term_lufs == pytest.approx(-3.01, abs=0.1)
    assert result.momentary_lufs == pytest.approx(-3.01, abs=0.1)
    assert result.channel_layout is ChannelLayout.MONO


def test_amplitude_change_tracks_decibel_change() -> None:
    """Halving tone amplitude lowers all readings by approximately 6.02 dB."""
    analyzer = LUFSAnalyzer()
    reference = analyzer.analyze(_tone(48_000), 48_000)
    quieter = analyzer.analyze(_tone(48_000, amplitude=0.5), 48_000)

    assert reference.integrated_lufs - quieter.integrated_lufs == pytest.approx(
        20.0 * np.log10(2.0), abs=0.02
    )


def test_stereo_channels_contribute_independently() -> None:
    """Two identical channels sum their energy, adding about 3.01 LU."""
    tone = _tone(48_000)
    stereo = np.column_stack((tone, tone)).astype(np.float32)
    analyzer = LUFSAnalyzer()

    mono_result = analyzer.analyze(tone, 48_000)
    stereo_result = analyzer.analyze(stereo, 48_000)

    assert stereo_result.channel_layout is ChannelLayout.STEREO
    assert stereo_result.integrated_lufs - mono_result.integrated_lufs == pytest.approx(
        10.0 * np.log10(2.0), abs=0.01
    )


def test_gating_returns_negative_infinity_for_silence_and_below_gate() -> None:
    """Silence and signals under the absolute gate have no gated loudness."""
    analyzer = LUFSAnalyzer()
    silence = np.zeros(48_000, dtype=np.float32)
    quiet = _tone(48_000, amplitude=1e-4)

    for samples in (silence, quiet):
        result = analyzer.analyze(samples, 48_000)
        assert result.integrated_lufs == float("-inf")

    assert analyzer.analyze(silence, 48_000).momentary_lufs == float("-inf")


def test_relative_gate_excludes_quiet_section_from_integrated_value() -> None:
    """A section 20 dB below the programme loudness is gated from integration."""
    loud = _tone(48_000, duration=2.0)
    quiet = _tone(48_000, duration=2.0, amplitude=0.1)
    analyzer = LUFSAnalyzer()

    reference = analyzer.analyze(loud, 48_000)
    with_quiet_section = analyzer.analyze(np.concatenate((loud, quiet)), 48_000)

    assert with_quiet_section.integrated_lufs == pytest.approx(
        reference.integrated_lufs, abs=0.4
    )


def test_short_input_uses_available_frames_for_momentary_and_short_term() -> None:
    """Inputs shorter than standard windows still produce finite readings."""
    result = LUFSAnalyzer().analyze(_tone(44_100, duration=0.2), 44_100)

    assert np.isfinite(result.integrated_lufs)
    assert result.momentary_lufs == pytest.approx(result.short_term_lufs)


@pytest.mark.parametrize("sample_rate", [32_000, 192_000, 0])
def test_unsupported_sample_rate_raises(sample_rate: int) -> None:
    samples = np.zeros(128, dtype=np.float32)

    with pytest.raises(ValueError, match="sample_rate"):
        LUFSAnalyzer().analyze(samples, sample_rate)


def test_invalid_dtype_shape_and_empty_input_raise() -> None:
    analyzer = LUFSAnalyzer()

    with pytest.raises(TypeError, match="float32"):
        analyzer.analyze(np.zeros(16, dtype=np.float64), 48_000)
    with pytest.raises(ValueError, match="one mono or two stereo"):
        analyzer.analyze(np.zeros((16, 3), dtype=np.float32), 48_000)
    with pytest.raises(ValueError, match="at least one frame"):
        analyzer.analyze(np.zeros(0, dtype=np.float32), 48_000)
