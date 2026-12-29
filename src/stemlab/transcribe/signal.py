"""Ortak ses işleme: tek kanala indirme, kısa süreli düzey, vuruş (atak) bulma, temel frekans."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import soxr

HOP_SECONDS = 0.01  # tüm çerçeve dizileri saniyede 100 değerdir
SILENCE_DB = -60.0  # bu tepe düzeyinin altındaki kanal boş sayılır


def librosa_module() -> ModuleType:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "Nota çıkarma için gereken 'librosa' kitaplığı yüklenemedi. "
            "stemlab'i 'cpu' ya da 'gpu' ekiyle yeniden kurun."
        ) from exc
    return librosa


def mono(audio: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    """``(örnek,)`` ya da ``(örnek, kanal)`` sesi tek kanala ve ``target_rate``'e indirir."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    elif data.ndim != 1:
        raise ValueError("Ses (örnek, kanal) biçiminde olmalı.")
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if sample_rate != target_rate and len(data):
        data = soxr.resample(data, sample_rate, target_rate, quality="HQ")
    return data


def is_silent(audio: np.ndarray) -> bool:
    data = np.asarray(audio)
    return data.size == 0 or float(np.abs(data).max()) < 10 ** (SILENCE_DB / 20)


def frames(signal: np.ndarray, size: int, hop: int) -> np.ndarray:
    """Ortası ``k * hop`` örneğinde olan pencereler, ``(çerçeve, size)`` görünümü."""
    padded = np.pad(signal, (size // 2, size))
    count = len(signal) // hop + 1
    return np.lib.stride_tricks.sliding_window_view(padded, size)[::hop][:count]


def _hop(rate: int) -> int:
    if rate % 100:
        raise ValueError(f"Örnekleme hızı 100'ün katı olmalı: {rate}")
    return rate // 100


def level_db(signal: np.ndarray, rate: int, window: float = 0.03) -> np.ndarray:
    """Kısa süreli RMS düzeyi (dBFS)."""
    size, hop = int(window * rate) | 1, _hop(rate)
    total = np.concatenate([[0.0], np.cumsum(np.square(signal, dtype=np.float64))])
    centre = np.arange(len(signal) // hop + 1) * hop
    low = np.clip(centre - size // 2, 0, len(signal))
    high = np.clip(centre + size // 2 + 1, 0, len(signal))
    return 10 * np.log10(np.maximum(total[high] - total[low], 0) / size + 1e-12)


def flux(
    signal: np.ndarray, rate: int, low: float = 30.0, high: float = 16000.0, window: float = 0.046
) -> np.ndarray:
    """Atak gücü: yarım oktavlık bantlarda düzey artışının (dB) ortalaması.

    Zemin, sinyalin tepe düzeyinin 60 dB altındadır; sessizlikteki sızıntı atak sayılmaz.
    """
    size, hop = 1 << round(np.log2(window * rate)), _hop(rate)
    frequency = np.fft.rfftfreq(size, 1 / rate)
    high = min(high, 0.45 * rate)
    count = max(1, round(4 * np.log2(high / low)))
    edges = low * (high / low) ** (np.arange(count + 1) / count)
    bands = np.unique(np.searchsorted(frequency, edges))
    shape = np.hanning(size + 1)[:-1].astype(np.float32)
    blocks = frames(signal, size, hop)
    power = np.empty((len(blocks), len(bands) - 1), dtype=np.float32)
    for at in range(0, len(blocks), 2048):
        spectrum = np.square(np.abs(np.fft.rfft(blocks[at : at + 2048] * shape, axis=1)))
        total = np.add.reduceat(spectrum, bands, axis=1)[:, : len(bands) - 1]
        power[at : at + len(total)] = total
    loudest = float(power.sum(axis=1).max(initial=0.0))
    if loudest <= 0:
        return np.zeros(len(blocks))
    db = 10 * np.log10(power + loudest * 1e-6)
    rise = np.zeros_like(db)
    rise[2:] = np.maximum(db[2:] - db[:-2], 0)
    return rise.mean(axis=1).astype(float)


def pick_peaks(curve: np.ndarray, threshold: float | np.ndarray, distance: int) -> np.ndarray:
    """``threshold`` üstündeki yerel tepeler; ``distance`` çerçeve içinde en güçlüsü kalır."""
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(np.r_[0.0, curve, 0.0], distance=max(1, distance))
    peaks = peaks - 1
    limit = np.broadcast_to(threshold, curve.shape)
    return peaks[curve[peaks] > limit[peaks]]


def refine_attack(
    signal: np.ndarray, rate: int, times: np.ndarray, span: float = 0.04
) -> np.ndarray:
    """Atak zamanlarını genlik zarfının yükselmeye başladığı ana çeker (saniye).

    Düzey, önceki 30 ms'nin en yüksek düzeyiyle karşılaştırılır: pes seste dalga tepeleri
    tek başına atak gibi görünür. En yüksek artış ilk tepeden sonra geldiği (10-20 ms geç)
    için en büyük artışın dörtte birine ulaşılan ilk an alınır.
    """
    from scipy.ndimage import maximum_filter1d

    step = max(1, rate // 1000)
    size, back = 4 * step, 30
    total = np.concatenate([[0.0], np.cumsum(np.square(signal, dtype=np.float64))])
    centre = np.arange(0, len(signal), step)
    level = np.sqrt(np.maximum(total[np.minimum(centre + size, len(signal))] - total[centre], 0))
    recent = maximum_filter1d(level, back, origin=(back - 1) // 2)  # son 30 ms
    rise = level[4:] - recent[:-4]
    milli = rate / step  # saniyedeki değer sayısı
    out = []
    for time in np.atleast_1d(times):
        first = max(0, int((time - span) * milli))
        part = rise[first : int((time + span) * milli) + 1]
        if not len(part) or part.max() <= 0:
            out.append(float(time))
            continue
        out.append((first + int(np.argmax(part > 0.25 * part.max())) + 4) / milli + 0.002)
    return np.asarray(out, dtype=float)


# -- temel frekans --------------------------------------------------------------------

_CANDIDATES = 6


def track_f0(
    signal: np.ndarray,
    rate: int,
    low: float,
    high: float,
    octave_cost: float = 0.02,
    voicing: float = 0.45,
    jump_cost: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek sesli kanalda çerçeve başına ``(frekans Hz, dönemsellik 0..1)``; sessizde frekans 0.

    Normalize özilinti (McLeod) tepelerinden adaylar alınır, en ucuz yol Viterbi ile
    seçilir. Özilinti dönemi ölçtüğü için temel bileşen zayıf olsa da oktav doğru çıkar.
    ``octave_cost`` dönemin katlarına (alt oktav) düşmeyi önler.
    """
    hop = _hop(rate)
    longest, shortest = int(np.ceil(rate / low)) + 2, max(2, int(rate / high) - 1)
    window = int(1.25 * rate / low)
    size = window + longest
    nfft = 1 << int(np.ceil(np.log2(size + longest)))
    blocks = frames(signal, size, hop)
    count = len(blocks)
    lags = np.zeros((count, _CANDIDATES))
    values = np.full((count, _CANDIDATES), -1.0)
    for at in range(0, count, 1024):
        part = blocks[at : at + 1024].astype(np.float64)
        part = part - part.mean(axis=1, keepdims=True)
        head = part.copy()
        head[:, window:] = 0
        cross = np.fft.irfft(
            np.conj(np.fft.rfft(head, nfft, axis=1)) * np.fft.rfft(part, nfft, axis=1), nfft, axis=1
        )[:, : longest + 1]
        total = np.cumsum(np.pad(np.square(part), ((0, 0), (1, 0))), axis=1)
        delay = np.arange(longest + 1)
        energy = total[:, window + delay[:-1]] - total[:, delay[:-1]]
        energy = energy + energy[:, :1]
        nsdf = 2 * cross[:, :longest] / np.maximum(energy, 1e-9)
        middle = nsdf[:, 1:-1]
        peak = (middle > nsdf[:, :-2]) & (middle >= nsdf[:, 2:]) & (middle > 0.2)
        peak[:, : shortest - 1] = False
        delay = np.arange(1, longest - 1)
        ranked = np.where(peak, middle - octave_cost * np.log2(delay / shortest), -9.0)
        best = np.argpartition(-ranked, _CANDIDATES, axis=1)[:, :_CANDIDATES]
        row = np.arange(len(part))[:, None]
        found = ranked[row, best] > -5
        a, b, c = nsdf[row, best], nsdf[row, best + 1], nsdf[row, best + 2]
        bend = a - 2 * b + c
        shift = np.where(np.abs(bend) > 1e-12, 0.5 * (a - c) / np.where(bend == 0, 1, bend), 0)
        lags[at : at + len(part)] = np.where(found, best + 1 + np.clip(shift, -0.5, 0.5), 0)
        values[at : at + len(part)] = np.where(found, b - 0.25 * (a - c) * shift, -1.0)

    pitch = np.log2(rate / np.maximum(lags, 1.0))
    good = values > 0
    cost = np.where(good, 1 - values + octave_cost * np.log2(np.maximum(lags, 1) / shortest), 9.0)
    # Son sütun: sessiz
    cost = np.concatenate([cost, np.full((count, 1), 1 - voicing)], axis=1)
    path = np.zeros((count, _CANDIDATES + 1), dtype=np.int8)
    score = cost[0].copy()
    step = np.full((_CANDIDATES + 1, _CANDIDATES + 1), 0.08)
    step[-1, -1] = 0.0
    for k in range(1, count):
        step[:-1, :-1] = np.minimum(jump_cost * np.abs(pitch[k - 1][:, None] - pitch[k]), 0.5)
        moved = score[:, None] + step
        path[k] = moved.argmin(axis=0)
        score = moved.min(axis=0) + cost[k]
    chosen = np.zeros(count, dtype=int)
    chosen[-1] = int(score.argmin())
    for k in range(count - 1, 0, -1):
        chosen[k - 1] = path[k, chosen[k]]
    voiced = chosen < _CANDIDATES
    row = np.arange(count)
    column = np.minimum(chosen, _CANDIDATES - 1)
    voiced &= lags[row, column] > 0
    f0 = np.where(voiced, rate / np.maximum(lags[row, column], 1), 0.0)
    return f0, np.where(voiced, np.clip(values[row, column], 0, 1), 0.0)
