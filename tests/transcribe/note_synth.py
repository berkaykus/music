"""Nota sınamaları için yapay ses ve karşılaştırma ölçüleri."""

from __future__ import annotations

import numpy as np

RATE = 22050


def hz(pitch: float, cents: float = 0.0) -> float:
    return 440.0 * 2 ** ((pitch - 69 + cents / 100) / 12)


def tone(frequency, seconds, harmonics, decay=3.0, release=0.015, rate=RATE):
    """Harmonikli, sönümlenen ses. ``frequency`` sayı ya da örnek başına dizi olabilir."""
    count = int(seconds * rate)
    time = np.arange(count) / rate
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(frequency, count)) / rate
    out = sum(a * np.sin((h + 1) * phase + h) for h, a in enumerate(harmonics))
    envelope = np.minimum(time / 0.004, 1) * np.exp(-decay * time)
    return out * envelope * np.minimum((seconds - time) / release, 1)


def render(notes, harmonics, cents=0.0, decay=3.0, rate=RATE, tail=0.5, noise=1e-3):
    """``(başlangıç, süre, perde)`` listesini sese çevirir."""
    total = int((max(s + d for s, d, _ in notes) + tail) * rate)
    out = np.random.default_rng(0).normal(0, noise, total)
    for start, seconds, pitch in notes:
        part = tone(hz(pitch, cents), seconds, harmonics, decay, rate=rate)
        at = int(start * rate)
        out[at : at + len(part)] += 0.3 * part
    return out.astype(np.float32)


def drum(kind: str, rate=RATE) -> np.ndarray:
    rng = np.random.default_rng(len(kind))
    time = np.arange(int(0.25 * rate)) / rate
    noise = rng.normal(0, 1, len(time))
    if kind == "kick":
        return np.sin(2 * np.pi * (50 * time + 4 * (1 - np.exp(-30 * time)))) * np.exp(-18 * time)
    if kind == "snare":
        return (0.4 * noise + 0.6 * np.sin(2 * np.pi * 190 * time)) * np.exp(-25 * time)
    if kind in ("low_tom", "mid_tom"):
        tune = 85 if kind == "low_tom" else 150
        return np.sin(2 * np.pi * tune * time) * np.exp(-12 * time)
    bright = np.diff(np.r_[0, np.diff(np.r_[0, noise])]) / 3
    return bright * np.exp(-(60 if kind == "hihat" else 8) * time)


def hits(times, kind, seconds, rate=RATE, gain=0.5) -> np.ndarray:
    out = np.random.default_rng(1).normal(0, 1e-4, int(seconds * rate))
    sound = drum(kind, rate)
    for time in times:
        at = int(time * rate)
        piece = sound[: len(out) - at]
        out[at : at + len(piece)] += gain * piece
    return out.astype(np.float32)


def scores(notes, truth, tolerance=0.05, pitch=True) -> dict[str, float]:
    """Bire bir eşleşmeyle duyarlılık, kesinlik, F1 ve başlangıç/bitiş hataları."""
    free = list(notes)
    starts, ends = [], []
    for start, seconds, value in truth:
        near = [
            n for n in free
            if abs(n.start - start) <= tolerance and (not pitch or n.pitch == value)
        ]  # fmt: skip
        if near:
            best = min(near, key=lambda n: abs(n.start - start))
            free.remove(best)
            starts.append(best.start - start)
            ends.append(abs(best.end - start - seconds) <= max(0.05, 0.2 * seconds))
    found = len(starts)
    precision, recall = found / max(len(notes), 1), found / len(truth)
    return {
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "precision": precision,
        "recall": recall,
        "onset_ms": 1000 * float(np.median(starts)) if starts else np.nan,
        "offset_ok": float(np.mean(ends)) if ends else 0.0,
    }
