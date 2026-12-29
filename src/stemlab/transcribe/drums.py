"""Davul vuruşları: her parçanın atakları General MIDI vurmalı çalgı notalarına çevrilir."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .signal import HOP_SECONDS, flux, is_silent, mono, pick_peaks, refine_attack
from .types import Note

_RATE = 44100
KICK, SNARE, LOW_TOM, MID_TOM, HIHAT, CRASH, RIDE = 36, 38, 45, 47, 42, 49, 51


# parça: (GM notası, bant Hz, tepeye göre en az düzey dB, iki vuruş arası en az saniye)
PIECES = {
    "kick": (KICK, (30, 6000), -22.0, 0.07),
    "snare": (SNARE, (100, 10000), -20.0, 0.06),
    "toms": (LOW_TOM, (50, 4000), -20.0, 0.07),
    "hihat": (HIHAT, (3000, 16000), -24.0, 0.06),
    "cymbals": (CRASH, (2000, 16000), -18.0, 0.15),
    "crash": (CRASH, (2000, 16000), -18.0, 0.15),
    "ride": (RIDE, (2000, 16000), -20.0, 0.08),
}
# Yalnız davul toplamı varken bant süzgeciyle ayrılan parçalar: (bant Hz, en az düzey dB)
_BANDS = {
    "kick": ((30.0, 110.0), -6.0),
    "snare": ((1200.0, 5000.0), -8.0),
    "hihat": ((8000.0, 16000.0), -14.0),
}
_SNARE_BODY = (150.0, 400.0)  # trampetin hi-hat'te bulunmayan gövde sesi
_CRASH_DB = -6.0  # zil kanalında bundan güçlü vuruş crash, zayıfı ride sayılır


def transcribe_drums(stems: Mapping[str, np.ndarray], sample_rate: int) -> list[Note]:
    """Davul parçalarının (kick, snare, toms, hihat, cymbals) vuruşları, zaman sırasıyla."""
    notes: list[Note] = []
    for name, audio in stems.items():
        if name not in PIECES:
            raise ValueError(f"Bilinmeyen davul parçası: {name}")
        if is_silent(audio):
            continue
        signal = mono(audio, sample_rate, _RATE)
        times, peaks, strength = _hits(signal, *PIECES[name][1:])
        pitches = [PIECES[name][0]] * len(times)
        if name == "toms":
            pitches = _tom_pitches(signal, times)
        elif name == "cymbals" and len(peaks):
            loud = peaks > np.percentile(peaks, 95) * 10 ** (_CRASH_DB / 20)
            pitches = [CRASH if hard else RIDE for hard in loud]
        notes += _notes(times, peaks, strength, pitches)
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def transcribe_drum_mix(audio: np.ndarray, sample_rate: int) -> list[Note]:
    """Parçalara ayrılmamış davul kanalından kaba tahmin: kick, trampet ve hi-hat.

    Tomlar çoğunlukla kick sanılır; parçalara ayrılmış kanallar her zaman daha iyidir.
    """
    from scipy.signal import butter, sosfiltfilt

    if is_silent(audio):
        return []
    signal = mono(audio, sample_rate, _RATE)

    def band_of(band: tuple[float, float]) -> np.ndarray:
        sos = butter(4, band, "bandpass", fs=_RATE, output="sos")
        return sosfiltfilt(sos, signal).astype(np.float32)

    notes: list[Note] = []
    for name, (band, floor) in _BANDS.items():
        times, peaks, strength = _hits(band_of(band), band, floor, PIECES[name][3])
        if name == "snare" and len(times):
            body = band_of(_SNARE_BODY)
            level = np.array([_rms(body, t) for t in times])
            keep = level > 0.5 * np.percentile(level, 90)
            times, peaks, strength = times[keep], peaks[keep], strength[keep]
        notes += _notes(times, peaks, strength, [PIECES[name][0]] * len(times))
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def _rms(signal: np.ndarray, time: float) -> float:
    part = signal[int(time * _RATE) :][: int(0.04 * _RATE)]
    return float(np.sqrt(np.mean(np.square(part)))) if len(part) else 0.0


def _hits(signal: np.ndarray, band, floor_db: float, gap: float):
    """Vuruşların zamanı, tepesi ve atak gücü (dB)."""
    curve = flux(signal, _RATE, *band, window=0.023)
    threshold = max(2.0, 0.2 * float(np.percentile(curve, 99.5)))
    frames = pick_peaks(curve, threshold, round(gap / HOP_SECONDS))
    if not len(frames):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    times = refine_attack(signal, _RATE, frames * HOP_SECONDS, 0.02)
    # Kayıt vuruş sürerken kesilmişse son tepe sinyalin dışına düşebilir.
    inside = (times * _RATE).astype(int) < len(signal)
    frames, times = frames[inside], times[inside]
    if not len(frames):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    peaks = np.array(
        [np.abs(signal[int(t * _RATE) : int((t + 0.04) * _RATE) + 1]).max() for t in times]
    )
    # Diğer parçaların sızıntısı: kanalın olağan vuruşundan çok zayıf olanlar atılır.
    usual = np.percentile(peaks, 90)
    keep = peaks > usual * 10 ** (floor_db / 20)
    return times[keep], peaks[keep], curve[frames][keep]


def _notes(times, peaks, strength, pitches) -> list[Note]:
    if not len(times):
        return []
    usual = np.percentile(peaks, 90)
    loudness = 20 * np.log10(peaks / usual)
    velocity = np.clip(np.round(105 + 2.5 * loudness), 20, 127).astype(int)
    sure = np.clip(strength / np.percentile(strength, 75), 0, 1)
    return [
        Note(float(t), 0.1, int(p), int(v), round(float(c), 3))
        for t, p, v, c in zip(times, pitches, velocity, sure, strict=True)
    ]


def _tom_pitches(signal: np.ndarray, times: np.ndarray) -> list[int]:
    """Tomları gövde frekansına göre pes ve orta diye ayırır; fark küçükse hepsi pestir."""
    size = int(0.12 * _RATE)
    frequency = np.fft.rfftfreq(4 * size, 1 / _RATE)
    inside = (frequency > 50) & (frequency < 350)
    tones = []
    for time in times:
        part = signal[int(time * _RATE) :][:size]
        power = np.abs(np.fft.rfft(part * np.hanning(len(part)), 4 * size))
        tones.append(np.log2(frequency[inside][int(power[inside].argmax())]))
    tones = np.asarray(tones)
    if len(tones) < 2:
        return [LOW_TOM] * len(tones)
    ordered = np.sort(tones)
    gap = int(np.diff(ordered).argmax())
    if ordered[gap + 1 :].mean() - ordered[: gap + 1].mean() < 0.25:
        return [LOW_TOM] * len(tones)
    return [LOW_TOM if t <= ordered[gap] else MID_TOM for t in tones]
