"""Ton (perde) değiştirme: süre, örnek sayısı ve zaman ekseni aynı kalır.

Kaydırmayı ``pedalboard`` içindeki Rubber Band (R3) yapar. Kitaplığın bu kullanımda iki
kusuru vardır; ikisi de burada giderilir, çünkü kaydırılan kanallar kaydırılmayan
davulla birlikte çalar:

1. Sabit oranla çağrılınca analiz adımı tam sayıya yuvarlanır ve ses saniyede 1-3 ms
   kayar (uzun şarkıda 100 ms'yi aşar). Kitaplık zamanı ancak oran dizi olarak verildiğinde
   ve kendi perde oranı 1'in altındayken doğru izler. Bu yüzden kitaplık her zaman bu kolda
   çalıştırılır, kalan fark "boyunu değiştir, sonra hızlı ya da yavaş oku" yöntemiyle elde
   edilir: ses uzatılır ya da kısaltılır, soxr ile özgün boyuna getirilirken perdesi değişir.
2. Çıktının başlangıcı orana bağlı olarak 1-50 ms kayıktır. Kayma, aynı ayarla işlenen
   kısa bir sınama sesinde ölçülür ve çıktı o kadar ötelenir.
"""

from __future__ import annotations

import functools
import math
from types import ModuleType

import numpy as np
import soxr

MIN_SEMITONES = -12.0
MAX_SEMITONES = 12.0

# Kitaplığa verilen perde (yarım ton) en çok budur. 0'a yakın değerlerde (-0,02) uzun seste
# 2-3 ms'lik yavaş salınım ölçüldü.
_ANCHOR = -0.5
# Aşağı kaydırmada bu kadarı boy değiştirmeye bırakılır, gerisini kitaplık yapar. Hepsini
# kitaplık yapınca pes akorlar 5-30 sent bozulur, hepsi boya bırakılınca zaman daha çok oynar.
_STRETCHED = 3.0
# Kitaplık başta ve sonda bir bölümü eksik bırakır; iki uca bu kadar sessizlik eklenir (saniye).
_LEAD_SECONDS = 0.1
_TAIL_SECONDS = 0.4
_PROBE_SECONDS = 12.0

# Ses rengi düzeltmesi
_FRAME_SECONDS = 0.046
_ENVELOPE_HZ = 650.0  # bundan sık değişen tayf ayrıntısı harmoniktir, ses rengi değil
_CORRECTED_HZ = (9000.0, 12000.0)  # düzeltme bu aralıkta azalarak biter
_MAX_GAIN = math.log(10 ** (24 / 20))
_FRAMES_PER_BLOCK = 512


def _library() -> ModuleType:
    try:
        import pedalboard
    except ImportError as exc:
        raise RuntimeError(
            "Ton değiştirme için gereken 'pedalboard' kitaplığı yüklenemedi. "
            "stemlab'i yeniden kurun."
        ) from exc
    return pedalboard


def shift(
    audio: np.ndarray, sample_rate: int, semitones: float, preserve_formants: bool = False
) -> np.ndarray:
    """``(örnek, kanal)`` sesi ``semitones`` yarım ton kaydırır; biçim ve boy aynı kalır.

    Düzey normalize edilmez, 0 dBFS üstü kırpılmaz. ``preserve_formants`` ses rengini
    (formantları) yerinde tutar; insan sesi içindir.
    """
    if not MIN_SEMITONES <= semitones <= MAX_SEMITONES:  # NaN da buraya düşer
        raise ValueError(f"Ton değişikliği -12 ile +12 yarım ton arasında olmalı: {semitones}")
    if semitones == 0:
        return audio
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim not in (1, 2):
        raise ValueError("Ses (örnek, kanal) biçiminde olmalı.")
    source = data[:, None] if data.ndim == 1 else data
    if not np.isfinite(source).all():
        source = np.nan_to_num(source, nan=0.0, posinf=0.0, neginf=0.0)
    if not source.any():  # boş kanal, sıfır örnek dahil
        return np.zeros_like(data)
    delay = _delay(float(semitones), int(sample_rate))
    shifted = _aligned(_run(source, sample_rate, semitones), delay, len(source))
    if preserve_formants:
        _restore_envelope(source, shifted, sample_rate)
    return shifted.reshape(data.shape)


def _run(source: np.ndarray, sample_rate: int, semitones: float) -> np.ndarray:
    """Kitaplık çağrısı. Sonuç girişten uzundur ve ``_delay`` kadar geç başlar."""
    library = _library()
    lead, tail = int(_LEAD_SECONDS * sample_rate), int(_TAIL_SECONDS * sample_rate)
    padded = np.pad(source.T, [(0, 0), (lead, tail)])
    pitch = min(_ANCHOR, semitones + _STRETCHED)
    stretch = 2 ** ((semitones - pitch) / 12)
    out = library.time_stretch(
        padded,
        float(sample_rate),
        stretch_factor=np.full(padded.shape[1], 1 / stretch),
        pitch_shift_in_semitones=pitch,
        high_quality=True,
        preserve_formants=False,
    )
    del padded
    out = np.asarray(out, dtype=np.float32).T
    # Oran önemlidir, mutlak hız değil.
    out = soxr.resample(np.ascontiguousarray(out), stretch * 1e6, 1e6, quality="VHQ")
    return out.reshape(-1, source.shape[1])


def _aligned(shifted: np.ndarray, delay: int, frames: int) -> np.ndarray:
    """``delay`` örnek geciken çıktıyı yerine çeker, boyu ``frames`` yapar."""
    out = np.zeros((frames, shifted.shape[1]), dtype=np.float32)
    start = max(0, -delay)
    piece = shifted[max(0, delay) :][: frames - start]
    out[start : start + len(piece)] = piece
    return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


# -- gecikme ölçümü ---------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _delay(semitones: float, sample_rate: int) -> int:
    """``_run`` çıktısının gecikmesi (örnek), baştaki pay dahil. Aynı ayarda hep aynıdır."""
    probe = _probe(sample_rate)
    out = _run(probe, sample_rate, semitones)
    size = max(len(probe), len(out))
    return _lag(probe[:, 0], out[:, 0], size, sample_rate)


def _probe(sample_rate: int) -> np.ndarray:
    """Belirgin başlangıçlı, geniş bantlı vuruşlar; aralıkları düzensizdir ki eşleşme tek olsun."""
    rng = np.random.default_rng(7)
    out = np.zeros(int(_PROBE_SECONDS * sample_rate), dtype=np.float32)
    time = np.arange(int(0.15 * sample_rate)) / sample_rate
    at = 0.2
    while at < _PROBE_SECONDS - 0.4:
        pitch = rng.uniform(150, 600)
        tone = sum(np.sin(2 * np.pi * pitch * h * time) / h for h in range(1, 9))
        start = int(at * sample_rate)
        out[start : start + len(time)] += (0.1 * np.exp(-30 * time) * tone).astype(np.float32)
        at += rng.uniform(0.2, 0.4)
    return out[:, None]


def _envelope(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    window = np.hanning(int(0.002 * sample_rate) | 1)
    power = np.convolve(np.square(signal, dtype=np.float64), window / window.sum(), "same")
    level = np.sqrt(np.maximum(power, 0.0))
    return level - level.mean()


def _lag(reference: np.ndarray, delayed: np.ndarray, size: int, sample_rate: int) -> int:
    """İki sesin genlik zarfları arasındaki gecikme (örnek), en çok ±250 ms."""
    limit = int(0.25 * sample_rate)
    n = 1 << (size + limit).bit_length()
    a = np.fft.rfft(_envelope(reference, sample_rate), n)
    b = np.fft.rfft(_envelope(delayed, sample_rate), n)
    correlation = np.fft.irfft(b * np.conj(a), n)
    return int(np.argmax(np.r_[correlation[-limit:], correlation[: limit + 1]])) - limit


# -- ses rengi ----------------------------------------------------------------------


def _restore_envelope(source: np.ndarray, shifted: np.ndarray, sample_rate: int) -> None:
    """``shifted``'ın kısa süreli tayf zarfını ``source``'unkine getirir (yerinde).

    Kitaplığın kendi formant seçeneği yukarı kaydırmadaki zaman kaymasıyla birlikte
    geldiği için kullanılmaz. Süzgeç sıfır fazlıdır, gecikme eklemez; kanallara aynı
    kazanç uygulanır, stereo görüntü değişmez. Her pencerenin enerjisi korunur.
    """
    size = 1 << round(math.log2(_FRAME_SECONDS * sample_rate))
    hop = size // 4
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    frequency = np.fft.rfftfreq(size, 1 / sample_rate)
    low, high = _CORRECTED_HZ
    weight = np.clip((high - frequency) / (high - low), 0.0, 1.0).astype(np.float32)
    lifter = np.zeros(size, dtype=np.float32)
    keep = int(sample_rate / _ENVELOPE_HZ)
    fade = 0.5 + 0.5 * np.cos(np.pi * np.arange(keep) / keep)
    lifter[:keep] = fade
    lifter[-keep + 1 :] = fade[1:][::-1]

    frames, channels = source.shape
    lead = size - hop  # ilk ve son örnekler de dört pencereyle örtülsün
    count = (frames + lead - 1) // hop + 1
    offsets = np.arange(size)
    norm = np.zeros(size, dtype=np.float32)
    for k in range(4):
        norm += np.roll(window * window, k * hop)
    norm = norm[:hop]  # örtüşme toplamı ``hop`` ile yinelenir

    def log_envelope(power: np.ndarray) -> np.ndarray:
        cepstrum = np.fft.irfft(0.5 * np.log(power + 1e-14), size, axis=1)
        return np.fft.rfft(cepstrum * lifter, axis=1).real

    def cut(signal: np.ndarray, first: int, blocks: int) -> np.ndarray:
        """``(pencere, örnek, kanal)``; sinyal dışı sıfırdır."""
        start = first * hop - lead
        stop = start + (blocks - 1) * hop + size
        part = signal[max(0, start) : min(frames, stop)]
        part = np.pad(part, [(max(0, -start), max(0, stop - frames)), (0, 0)])
        return part[offsets + hop * np.arange(blocks)[:, None]] * window[None, :, None]

    carry = np.zeros((lead, channels), dtype=np.float32)
    pending: tuple[int, np.ndarray] | None = None  # yazılan yer bir sonraki blokta da okunur
    for first in range(0, count, _FRAMES_PER_BLOCK):
        blocks = min(_FRAMES_PER_BLOCK, count - first)
        wanted = np.square(np.abs(np.fft.rfft(cut(source, first, blocks), axis=1))).sum(axis=2)
        spectrum = np.fft.rfft(cut(shifted, first, blocks), axis=1)
        if pending is not None:
            _store(shifted, *pending)
        power = np.square(np.abs(spectrum)).sum(axis=2)
        gain = np.clip(log_envelope(wanted) - log_envelope(power), -_MAX_GAIN, _MAX_GAIN)
        gain = np.exp(gain * weight)
        before, after = power.sum(axis=1), (power * gain * gain).sum(axis=1)
        gain *= np.sqrt(before / np.maximum(after, 1e-30))[:, None]
        pieces = np.fft.irfft(spectrum * gain[:, :, None], size, axis=1) * window[None, :, None]

        total = np.zeros((blocks * hop + lead, channels), dtype=np.float32)
        total[:lead] = carry
        for k in range(4):  # aynı ``k`` pencereleri örtüşmez, tek seferde toplanır
            part = pieces[k::4]
            if len(part):
                at = k * hop
                total[at : at + len(part) * size] += part.reshape(-1, channels).astype(np.float32)
        carry = total[blocks * hop :].copy()
        done = total[: blocks * hop] / np.tile(norm, blocks)[:, None]
        pending = (first * hop - lead, done)
    if pending is not None:
        _store(shifted, *pending)


def _store(target: np.ndarray, start: int, data: np.ndarray) -> None:
    skip = max(0, -start)
    piece = data[skip:][: len(target) - start - skip]
    target[start + skip : start + skip + len(piece)] = piece
