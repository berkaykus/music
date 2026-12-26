"""Örtüşen model çıkışlarını, toplamları girişi aşmayacak biçimde paylaştırır.

Bazı modellerde her enstrümanın çıkışı ötekilerden habersizdir: aynı ses iki çıkışta birden
bulunabilir. Bunları tek tek girişten çıkarmak sesi iki kez eksiltir ve artık kanalda ters
fazlı kopya bırakır. Burada her zaman-frekans hücresinde iki kural uygulanır:

1. Kestirimlerin genlikleri toplamı girişin genliğini geçemez; geçiyorsa hepsi aynı oranda kısılır.
2. Çıkarma sonunda kalan, girişten yüksek olamaz; olacaksa kestirimler yine birlikte kısılır.

Yalnızca gerçel 0–1 pay vermeye (fazı girişten almaya) göre SDR ölçümde 0–1 dB daha yüksektir.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..scratch import scratch_array
from .base import check_cancel

_SIZE = 2048
_HOP = _SIZE // 4
_FRAMES = 512  # bir seferde işlenen pencere sayısı (yaklaşık 6 sn)


def _limit(source: np.ndarray, estimates: np.ndarray) -> np.ndarray:
    """(2, t, f) giriş ve (k, 2, t, f) çıkış tayfları → kısılmış çıkış tayfları."""
    level = np.abs(source)
    total = np.abs(estimates).sum(axis=0)
    limited = estimates * np.minimum(1.0, level / np.maximum(total, 1e-12))
    combined = limited.sum(axis=0)
    # |giriş − a·toplam| ≤ |giriş| koşulunu sağlayan en büyük a.
    along = combined.real * source.real + combined.imag * source.imag
    power = np.square(combined.real) + np.square(combined.imag)
    return limited * np.clip(2 * along / np.maximum(power, 1e-20), 0.0, 1.0)


def share(
    source: np.ndarray,
    estimates: dict[str, np.ndarray],
    workdir: Path,
    cancel: threading.Event | None = None,
) -> dict[str, np.ndarray]:
    """``source`` ve her kestirim (2, n) boyutundadır; aynı adlarla yeni diziler döner."""
    length = source.shape[1]
    window = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_SIZE) / _SIZE)).astype(np.float32)
    result = {name: scratch_array(workdir, source.shape) for name in estimates}

    def spectrum(signal: np.ndarray, start: int, span: int) -> np.ndarray:
        part = np.asarray(signal[:, max(start, 0) : min(start + span, length)])
        left = max(-start, 0)
        part = np.pad(part, ((0, 0), (left, span - left - part.shape[1])))
        frames = np.lib.stride_tricks.sliding_window_view(part, _SIZE, axis=1)[:, ::_HOP]
        return np.fft.rfft(frames * window, axis=2)

    # İlk pencere başlangıçtan önce başlar ki uçtaki örnekler de dört pencereyle kapsansın.
    for first in range(_HOP - _SIZE, length, _FRAMES * _HOP):
        check_cancel(cancel)
        span = _SIZE + (_FRAMES - 1) * _HOP
        mix = spectrum(source, first, span)
        limited = _limit(mix, np.stack([spectrum(e, first, span) for e in estimates.values()]))
        begin, end = max(first, 0), min(first + span, length)
        for name, part in zip(estimates, limited, strict=True):
            frames = np.fft.irfft(part, n=_SIZE, axis=2) * (window / 2)
            block = np.zeros((2, span), dtype=np.float32)
            for index in range(_FRAMES):
                at = index * _HOP
                block[:, at : at + _SIZE] += frames[:, index]
            result[name][:, begin:end] += block[:, begin - first : end - first]
    return result
