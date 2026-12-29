"""Tek sesli kanalların (bas, ana vokal) notaları.

Temel frekans izlenir, en az nota değişimiyle yarım ton basamaklarına oturtulur (vibrato ve
kayma yeni nota sayılmaz), aynı perdede yinelenen notalar ataklardan ayrılır.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np

from .signal import (
    HOP_SECONDS,
    flux,
    is_silent,
    level_db,
    mono,
    pick_peaks,
    refine_attack,
    track_f0,
)
from .types import Note, parse_pitch


@dataclass(frozen=True)
class _Voice:
    """Kanal türüne göre ayarlar."""

    rate: int
    low: int  # aranan en pes ve en tiz nota
    high: int
    spread: float  # nota içinde olağan sapma (yarım ton)
    change: float  # nota değişiminin bedeli, "uymayan çerçeve" cinsinden
    range_db: float  # tepe düzeyin bu kadar altı sessiz sayılır
    shortest: float  # en kısa nota (saniye)
    attack: float  # aynı perdeyi bölen atağın en az gücü (dB)
    dip_db: float  # aynı perdeyi bölen düzey düşüşü
    octave_cost: float
    residue_db: float  # çevredeki notalardan bu kadar zayıf olan nota artıktır
    fall_db: float  # ataksız başlayan notada, öncekine göre bu kadar düşüş de artıktır


# Üst sınır Sol telinin 20. perdesidir (Mi bemol 4): tabın yazabildiği en tiz nota.
_BASS = _Voice(8000, 23, 63, 0.35, 3.0, 35.0, 0.05, 2.0, 2.0, 0.02, 14.0, 8.0)
_MELODY = _Voice(16000, 40, 86, 0.6, 6.0, 35.0, 0.08, 4.0, 6.0, 0.03, 24.0, 15.0)


def transcribe_bass(
    audio: np.ndarray, sample_rate: int, tuning_cents: float | None = None
) -> list[Note]:
    """Bas gitar notaları (Si0..Sol4). ``tuning_cents`` verilmezse kanalın kendisinden ölçülür."""
    notes = _transcribe(audio, sample_rate, _BASS, tuning_cents)
    if not notes:
        return []
    signal = mono(audio, sample_rate, _BASS.rate)
    offset = 0.0 if tuning_cents is None else tuning_cents / 100
    notes = [_octave_checked(note, signal, offset) for note in notes]
    # Tüm parçada bir iki kısa nota için 5 telli akort gerekmez; bunlar gürültüdür.
    low = [note for note in notes if note.pitch < _LOW_E]
    if len(low) < 0.01 * len(notes):
        notes = [note for note in notes if note.pitch >= _LOW_E or note.duration > 0.5]
    return notes


def _octave_checked(note: Note, signal: np.ndarray, offset: float) -> Note:
    """Bir oktav pes okunmuş notayı düzeltir.

    Gerçek perdede tek numaralı harmonikler (1, 3, 5, 7) de vardır. Yalnız çiftler güçlüyse
    ses bir oktav tizdir. Mi1'in altında ayrıca Si+Fa diyez gibi bir beşli aralığı da pes
    ortak kökü taklit eder: 2, 3, 4, 6 güçlü, 1, 5, 7 yok.
    """
    if note.pitch > 40:
        return note
    first, last = int((note.start + 0.02) * _BASS.rate), int(note.end * _BASS.rate)
    part = signal[first : min(last, first + int(0.4 * _BASS.rate))]
    if len(part) < 0.05 * _BASS.rate:
        return note
    size = 1 << 15
    spectrum = np.abs(np.fft.rfft(part * np.hanning(len(part)), size))
    step = _hz(note.pitch + offset) * size / _BASS.rate
    peaks = []
    for number in range(1, 9):
        reach = max(2, 0.03 * number * step)
        around = spectrum[int(number * step - reach) : int(number * step + reach) + 1]
        peaks.append(float(around.max()))
    db = 20 * np.log10(np.asarray(peaks) / max(peaks) + 1e-9)
    upper = max(db[2], db[4], db[6]) < -17 and db[0] < -9
    fifth = note.pitch < _LOW_E and max(db[0], db[4], db[6]) < -15.5
    if (upper or fifth) and max(db[1], db[3]) > -6:
        return replace(note, pitch=note.pitch + 12)
    return note


def transcribe_melody(
    audio: np.ndarray,
    sample_rate: int,
    tuning_cents: float | None = None,
    lowest: str = "E2",
    highest: str = "D6",
) -> list[Note]:
    """Tek sesli ezgi (ana vokal) notaları."""
    voice = _Voice(**{**_MELODY.__dict__, "low": parse_pitch(lowest), "high": parse_pitch(highest)})
    return _transcribe(audio, sample_rate, voice, tuning_cents)


def _transcribe(
    audio: np.ndarray, sample_rate: int, voice: _Voice, tuning_cents: float | None
) -> list[Note]:
    if is_silent(audio):
        return []
    signal = mono(audio, sample_rate, voice.rate)
    f0, periodicity = track_f0(
        signal, voice.rate, _hz(voice.low - 0.7), _hz(voice.high + 0.7), voice.octave_cost
    )
    level = level_db(signal, voice.rate)
    top = float(np.percentile(level[level > level.max() - 50], 95))
    active = (f0 > 0) & (level > top - voice.range_db)
    if not active.any():
        return []
    pitch = np.where(active, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    offset = _own_tuning(pitch) if tuning_cents is None else tuning_cents / 100
    pitch -= offset

    states = _staircase(pitch, voice)
    onsets = flux(signal, voice.rate, 60)
    attacks = _attacks(onsets, level, voice)
    notes = []
    for first, last, value in _segments(states, attacks, voice):
        note = _note(first, last, value, pitch, periodicity, level, top, voice)
        if note is not None:
            notes.append(note)
    notes = _without_residue(notes, attacks, level, voice)
    return _aligned(notes, attacks, signal, voice.rate)


_PASSING = 0.09  # ataksız ve bundan kısa perde geçiştir (saniye)
_LOW_E = 28  # 4 telli basın en pes sesi


def _hz(pitch: float) -> float:
    return 440.0 * 2 ** ((pitch - 69) / 12)


def _own_tuning(pitch: np.ndarray) -> float:
    """Kanalın yarım ton ızgarasına göre ortalama kayması (yarım ton)."""
    angle = 2 * np.pi * pitch[np.isfinite(pitch)]
    return float(np.angle(np.exp(1j * angle).sum()) / (2 * np.pi))


def _staircase(pitch: np.ndarray, voice: _Voice) -> np.ndarray:
    """Çerçeve başına nota numarası, sessizde 0. Viterbi: uyumsuzluk + değişim bedeli."""
    values = np.arange(voice.low, voice.high + 1)
    count = len(pitch)
    voiced = np.isfinite(pitch)
    error = np.abs(np.nan_to_num(pitch)[:, None] - values) / voice.spread
    cost = np.where(voiced[:, None], np.minimum(0.5 * error**2, 1.5), 0.55)
    # Son sütun sessizliktir. Seslide sessiz kalmak, sessizde nota tutmaktan pahalıdır.
    cost = np.concatenate([cost, np.where(voiced, 1.2, 0.0)[:, None]], axis=1)
    source = np.zeros((count, cost.shape[1]), dtype=np.int16)
    stay = np.arange(cost.shape[1])
    score = cost[0].copy()
    for k in range(1, count):
        best = int(score.argmin())
        jump = score[best] + voice.change
        source[k] = np.where(score <= jump, stay, best)
        score = np.minimum(score, jump) + cost[k]
    state = int(score.argmin())
    out = np.zeros(count, dtype=int)
    for k in range(count - 1, -1, -1):
        out[k] = 0 if state == len(values) else values[state]
        state = int(source[k, state])
    return out


def _attacks(onsets: np.ndarray, level: np.ndarray, voice: _Voice) -> np.ndarray:
    """Nota başlatabilecek ataklar (çerçeve): tayfta sıçrama ve düzeyde belirgin toparlanma."""
    peaks = pick_peaks(onsets, voice.attack, round(voice.shortest / HOP_SECONDS))
    kept = []
    for k in peaks:
        before = level[max(0, k - 5) : k + 1].min()
        after = level[k : k + 6].max()
        if after - before > voice.dip_db:
            kept.append(k)
    return np.asarray(kept, dtype=int)


def _segments(states: np.ndarray, attacks: np.ndarray, voice: _Voice) -> list[tuple[int, int, int]]:
    """``(ilk, son, nota)`` parçaları; atak, aynı perdedeki parçayı böler."""
    edges = np.flatnonzero(np.diff(states)) + 1
    shortest = round(voice.shortest / HOP_SECONDS)
    out = []
    for first, last in zip(np.r_[0, edges], np.r_[edges, len(states)], strict=True):
        if states[first] == 0:
            continue
        inside = [k for k in attacks if first + shortest <= k <= last - shortest]
        points = [first, *inside, last]
        out.extend((a, b, int(states[first])) for a, b in itertools.pairwise(points))
    return out


def _note(first, last, value, pitch, periodicity, level, top, voice) -> Note | None:
    if (last - first) * HOP_SECONDS < voice.shortest:
        return None
    part = pitch[first:last]
    voiced = np.isfinite(part)
    if voiced.sum() < 0.4 * (last - first):
        return None
    core = part[voiced]
    fit = float(np.mean(np.abs(core - value) < 0.8))
    confidence = fit * float(np.mean(periodicity[first:last][voiced]))
    loudness = float(level[first:last].max()) - top
    return Note(
        start=first * HOP_SECONDS,
        duration=(last - first) * HOP_SECONDS,
        pitch=value,
        velocity=int(np.clip(round(100 + 2.2 * loudness), 20, 127)),
        confidence=round(confidence, 3),
    )


def _without_residue(
    notes: list[Note], attacks: np.ndarray, level: np.ndarray, voice: _Voice
) -> list[Note]:
    """Susturulan telin tınısını ve diğer enstrümanların sızıntısını atar.

    Ayrılmış basta iki nota arasında, 10-25 dB zayıf ve rastgele pes perdeli kısa sesler
    kalır; gerçek nota ise ya yeni bir atakla başlar ya da düzeyi korur.
    """
    if not notes:
        return []
    # İlk 30 ms önceki notanın kuyruğunu taşıyabilir.
    spans = [(round(n.start / HOP_SECONDS), round(n.end / HOP_SECONDS)) for n in notes]
    body = np.array([level[min(a + 3, b - 1) : min(a + 15, b)].max() for a, b in spans])
    starts = np.array([n.start for n in notes])
    out = []
    for k, (note, (first, _)) in enumerate(zip(notes, spans, strict=True)):
        around = body[np.abs(starts - note.start) < 4.0]
        if body[k] < np.percentile(around, 80) - voice.residue_db:
            continue
        struck = len(attacks) and np.abs(attacks - first).min() <= 5
        joined = k > 0 and first - spans[k - 1][1] <= 5
        if joined and not struck and body[k] < level[max(0, first - 5)] - voice.fall_db:
            continue
        if joined and not struck and note.duration < _PASSING and out:
            # Kayarken geçilen perde ayrı nota değildir; süresi öncekine eklenir
            if note.start - out[-1].end < 0.05:
                out[-1] = replace(out[-1], duration=note.end - out[-1].start)
            continue
        if note.pitch < _LOW_E and voice is _BASS:
            # 5 telli bas seyrektir, 30 Hz dolayındaki gürültü sıktır: belirgin nota aranır
            clear = struck and note.duration > 0.1 and body[k] > np.percentile(around, 80) - 8
            if not clear and not (note.duration > 0.5 and note.confidence > 0.95):
                continue
        out.append(note)
    return out


def _aligned(notes: list[Note], attacks: np.ndarray, signal: np.ndarray, rate: int) -> list[Note]:
    """Başlangıçları yakındaki atağa çeker; notalar birbirine taşmaz."""
    exact = refine_attack(signal, rate, attacks * HOP_SECONDS) if len(attacks) else np.zeros(0)
    out: list[Note] = []
    for note in notes:
        start = note.start
        if len(exact):
            nearest = float(exact[np.abs(exact - start).argmin()])
            if -0.06 < nearest - start < 0.05 and (not out or nearest > out[-1].start + 0.03):
                start = nearest
        if out and out[-1].end > start:
            out[-1] = replace(out[-1], duration=start - out[-1].start)
        out.append(replace(note, start=float(start), duration=float(note.end - start)))
    return [n for n in out if n.duration > 0.02]
