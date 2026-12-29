"""Nota ve akor ağlarının sınamalardaki yer tutucuları: model indirmez, aynı biçimde çıkış verir.

Amaç doğruluk değil; penceresinden dosyasına bütün akışın gerçek modelsiz çalışabilmesidir.
"""

from __future__ import annotations

import numpy as np

from .signal import frames

_RATE = 16000
_HOP = 160
_SIZE = 4096
_EARLY = 4  # çerçeve


def activations(window: np.ndarray) -> tuple[np.ndarray, ...]:
    """Tayfta belirgin tepe yapan tuşlar çalıyor sayılır; tepe belirirken nota başlar."""
    pitch = 21 + np.arange(88)
    turn = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / _RATE * np.arange(_SIZE)[:, None]
    blocks = (frames(window, _SIZE, _HOP) * np.hanning(_SIZE)).astype(np.float32)
    level = np.hypot(blocks @ np.cos(turn).astype("f4"), blocks @ np.sin(turn).astype("f4"))
    # Pencere sesi yarı boyu kadar erken görür.
    level = np.pad(level, ((_EARLY, 0), (0, 0)))[: len(level)]
    side = np.pad(level, ((0, 0), (1, 1)))
    peak = (level > side[:, :-2]) & (level >= side[:, 2:]) & (pitch >= 40)
    loud = peak & (level > 0.3 * level.max(axis=1, keepdims=True)) & (level > 5)
    frame = loud.astype(np.float32)
    before = np.pad(frame, ((8, 0), (0, 0)))[: len(frame)]
    rising = frame * (1 - before)
    # Ağınki gibi tek tepeli eğri: 8 çerçevelik basamağın ortası en yüksek
    shape = np.hanning(9)[1:-1]
    onset = np.apply_along_axis(lambda c: np.convolve(c, shape / shape.sum(), "same"), 0, rising)
    return onset.astype(np.float32), np.zeros_like(frame), frame, 0.6 * frame


def chord_heads(spectrum: np.ndarray) -> list[np.ndarray]:
    """Akor ağının altı çıkışı: sesleri en çok duyulan majör ya da minör akor olası sayılır."""
    # Oktavda 36 bölme, Do1'den başlar; notanın yeri üç bölmenin ortasıdır.
    chroma = np.roll(spectrum[0], 1, axis=1).reshape(-1, 7, 12, 3).sum(axis=(1, 3))
    chroma = chroma / np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-9)
    tones = [
        [(root + step) % 12 for step in (0, third, 7)] for third in (4, 3) for root in range(12)
    ]
    match = np.exp(12 * chroma[:, tones].sum(axis=2))
    sounding = chroma.any(axis=1, keepdims=True)
    match = np.where(sounding, match / match.sum(axis=1, keepdims=True), 0)
    none = 1.0 - sounding
    count = len(chroma)
    triad = np.hstack([none, match, np.zeros((count, 48))])
    bass = np.hstack([none, match[:, :12] + match[:, 12:]])
    plain = [np.eye(size)[np.zeros(count, dtype=int)] for size in (4, 4, 3, 3)]
    return [part.astype(np.float32) for part in (triad, bass, *plain)]
