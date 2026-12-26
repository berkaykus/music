"""Ton değiştirme: perde doğruluğu, boy, zaman hizası, düzey ve uç durumlar."""

from __future__ import annotations

import builtins
import itertools

import numpy as np
import pytest

from stemlab import pitch

SHIFTS = [-12, -5, -1, 0.5, 2, 7, 12]


def tones(rate: int, seconds: float, *frequencies: float, level: float = 0.2) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    total = sum(level * np.sin(2 * np.pi * f * t) for f in frequencies)
    return total.astype(np.float32)[:, None]


def measured_hz(signal: np.ndarray, rate: int, near: float) -> float:
    """``near`` çevresindeki en güçlü bileşenin frekansı (parabolik ara değer)."""
    size = 1 << 19
    middle = signal[rate // 2 : -rate // 2]
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle)), size))
    bins = np.arange(len(spectrum)) * rate / size
    inside = np.flatnonzero((bins > near * 0.95) & (bins < near * 1.05))
    peak = inside[np.argmax(spectrum[inside])]
    a, b, c = np.log(spectrum[peak - 1 : peak + 2])
    return (peak + 0.5 * (a - c) / (a - 2 * b + c)) * rate / size


def cents(measured: float, expected: float) -> float:
    return 1200 * np.log2(measured / expected)


def hits(rate: int, seconds: float, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    signal, times = np.zeros(int(rate * seconds)), np.arange(0.3, seconds - 0.4, step)
    t = np.arange(int(0.15 * rate)) / rate
    hit = 0.2 * np.exp(-30 * t) * np.sign(np.sin(2 * np.pi * 220 * t + 0.01))
    for at in times:
        start = int(at * rate)
        signal[start : start + len(hit)] += hit
    return signal.astype(np.float32), times


def lag_ms(before: np.ndarray, after: np.ndarray, rate: int) -> float:
    """Genlik zarflarının çapraz ilintisinden gecikme; modülün kendi ölçümünden bağımsızdır."""
    window = np.hanning(int(0.003 * rate) | 1)

    def envelope(x: np.ndarray) -> np.ndarray:
        level = np.sqrt(np.maximum(np.convolve(x.astype(float) ** 2, window, "same"), 0))
        return level - level.mean()

    n, limit = 2 * len(before), int(0.06 * rate)
    spectrum = np.fft.rfft(envelope(after), n) * np.conj(np.fft.rfft(envelope(before), n))
    correlation = np.fft.irfft(spectrum, n)
    around = np.r_[correlation[-limit:], correlation[: limit + 1]]
    return (int(np.argmax(around)) - limit) / rate * 1000


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("semitones", SHIFTS)
def test_pitch_length_and_level(rate, semitones):
    notes = (440.0, 554.37, 659.26)
    source = tones(rate, 3, *notes)
    out = pitch.shift(source, rate, semitones)
    assert out.shape == source.shape and out.dtype == np.float32
    for note in notes:
        expected = note * 2 ** (semitones / 12)
        assert abs(cents(measured_hz(out[:, 0], rate, expected), expected)) < 1
    middle = slice(rate // 2, -rate // 2)
    change = 20 * np.log10(out[middle].std() / source[middle].std())
    assert abs(change) < 0.3


@pytest.mark.parametrize("semitones", SHIFTS)
def test_onsets_stay_in_time_from_start_to_end(semitones):
    """Kitaplığın sabit oranlı kullanımında bu ses 30 sn sonunda 30-90 ms kayar."""
    rate = 44100
    source, times = hits(rate, 30, step=1.0)
    out = pitch.shift(source[:, None], rate, semitones)[:, 0]
    lags = []
    for at in times:
        part = slice(int((at - 0.1) * rate), int((at + 0.25) * rate))
        lags.append(lag_ms(source[part], out[part], rate))
    assert abs(np.median(lags)) < 1
    assert abs(np.median(lags[:5])) < 2 and abs(np.median(lags[-5:])) < 2
    assert np.abs(lags).max() < 3  # tek vuruşta adım yuvarlamasının payı da vardır


@pytest.mark.parametrize("semitones", [-7, 7])
def test_formant_correction_keeps_time_and_level(semitones):
    rate = 44100
    source, _ = hits(rate, 5)
    out = pitch.shift(source[:, None], rate, semitones, preserve_formants=True)[:, 0]
    assert len(out) == len(source)
    assert abs(lag_ms(source, out, rate)) < 2
    assert abs(20 * np.log10(out.std() / source.std())) < 1


@pytest.mark.parametrize("semitones", [-5, 5])
def test_formants_stay_in_place(semitones):
    """Yapay sesli harf: temel frekans kayar, 700/1220/2600 Hz tepeleri yerinde kalır."""
    rate, f0 = 44100, 130.0
    t = np.arange(3 * rate) / rate

    def vowel(base: float) -> np.ndarray:
        total = np.zeros(len(t))
        for h in range(1, int(8000 / base)):
            f = h * base
            level = sum(1 / (1 + ((f - c) / 120) ** 2) for c in (700, 1220, 2600)) + 0.003
            total += level * np.sin(2 * np.pi * f * t + h * h)
        return (0.05 * total).astype(np.float32)[:, None]

    def bands(x: np.ndarray) -> np.ndarray:
        power = np.abs(np.fft.rfft(x[rate // 2 : -rate // 2, 0])) ** 2
        f = np.fft.rfftfreq(2 * rate, 1 / rate)
        edges = np.geomspace(300, 4000, 12)
        found = [power[(f >= a) & (f < b)].sum() for a, b in itertools.pairwise(edges)]
        return 10 * np.log10(np.array(found) / sum(found))

    source, ideal = vowel(f0), bands(vowel(f0 * 2 ** (semitones / 12)))
    kept = pitch.shift(source, rate, semitones, preserve_formants=True)
    plain = pitch.shift(source, rate, semitones)
    expected = f0 * 2 ** (semitones / 12) * 5
    assert abs(cents(measured_hz(kept[:, 0], rate, expected), expected)) < 3

    def error(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean((bands(x) - ideal) ** 2)))

    assert error(kept) < 0.65 * error(plain)


def test_zero_shift_returns_input_without_the_library(monkeypatch):
    monkeypatch.setattr(pitch, "_library", lambda: pytest.fail("kitaplık çağrılmamalı"))
    source = tones(44100, 0.1, 440)
    assert pitch.shift(source, 44100, 0) is source
    assert pitch.shift(source, 44100, 0.0, preserve_formants=True) is source


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize("formants", [False, True])
def test_stereo_channels_stay_separate(rate, formants):
    left, right = tones(rate, 1.5, 440), tones(rate, 1.5, 660, level=0.05)
    source = np.hstack([left, right])
    out = pitch.shift(source, rate, 3, formants)
    assert out.shape == source.shape
    for channel, note in ((0, 440), (1, 660)):
        expected = note * 2 ** (3 / 12)
        assert abs(cents(measured_hz(out[:, channel], rate, expected), expected)) < 2
    # Yan kanala sızıntı yok: soldaki nota sağda görünmez.
    middle = out[rate // 2 : -rate // 2]
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))[:, None], axis=0))
    at = round(440 * 2 ** (3 / 12) * len(middle) / rate)
    assert spectrum[at, 1] < 0.01 * spectrum[at, 0]


@pytest.mark.parametrize("formants", [False, True])
@pytest.mark.parametrize("frames", [0, 1, 100, 30000])
def test_silence_and_short_input(formants, frames):
    out = pitch.shift(np.zeros((frames, 2), np.float32), 44100, 5, formants)
    assert out.shape == (frames, 2) and not out.any()
    noise = 0.1 * np.random.default_rng(1).standard_normal((frames, 1)).astype(np.float32)
    out = pitch.shift(noise, 44100, -5, formants)
    assert out.shape == noise.shape and np.isfinite(out).all()


def test_silent_stretch_inside_audio_stays_silent():
    rate = 44100
    source = tones(rate, 3, 440)
    source[rate : 2 * rate] = 0
    out = pitch.shift(source, rate, 4, preserve_formants=True)
    assert np.isfinite(out).all()
    assert np.abs(out[int(1.2 * rate) : int(1.8 * rate)]).max() < 1e-4


def test_first_and_last_moments_are_kept():
    source = tones(44100, 2, 440)
    for semitones in (-12, 12):
        out = pitch.shift(source, 44100, semitones)
        for edge in (out[:2205], out[-2205:]):
            assert edge.std() > 0.4 * source.std()


def test_levels_above_full_scale_are_not_clipped():
    source = tones(44100, 1.5, 440, level=1.8)
    out = pitch.shift(source, 44100, 2)
    assert np.abs(out[22050:44100]).max() > 1.6


def test_invalid_samples_do_not_spread():
    source = tones(44100, 1, 440)
    source[1000] = np.nan
    assert np.isfinite(pitch.shift(source, 44100, 2)).all()


@pytest.mark.parametrize("semitones", [-12.01, 13, float("nan"), float("inf")])
def test_out_of_range(semitones):
    with pytest.raises(ValueError, match="-12 ile"):
        pitch.shift(tones(44100, 0.1, 440), 44100, semitones)


def test_missing_library_is_explained(monkeypatch):
    real = builtins.__import__

    def without(name, *args, **kwargs):
        if name == "pedalboard":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    pitch._delay.cache_clear()
    monkeypatch.setattr(builtins, "__import__", without)
    with pytest.raises(RuntimeError, match="Ton değiştirme için"):
        pitch.shift(tones(44100, 0.1, 440), 44100, 2)
