"""Doğru yanıtı bilinen yapay parçalar."""

from __future__ import annotations

import numpy as np
from note_synth import RATE, hits, hz, render, tone

FULL = (1.0, 0.6, 0.4, 0.25, 0.15, 0.1)
WEAK = (0.08, 1.0, 0.5, 0.35, 0.2, 0.1)  # temel bileşen 2. harmoniğin 22 dB altında
E1, D1, B0 = 28, 26, 23


def line(pitches, bpm, per_beat=2, length=0.9, start=0.3):
    step = 60 / bpm / per_beat
    return [(start + k * step, length * step, p) for k, p in enumerate(pitches) if p is not None]


def bass_cases():
    rng = np.random.default_rng(3)
    walk = np.clip(E1 + 7 + np.cumsum(rng.integers(-4, 5, 48)), E1, E1 + 24).tolist()
    riff = [E1, E1, 40, E1, 31, E1, 33, 31] * 6
    low = [B0, D1, E1, D1, B0, 33, D1, E1] * 3
    return {
        "yuruyen": (line(walk, 110), FULL, {}),
        "zayif_temel": (line(walk, 110), WEAK, {}),
        "yinelenen": (line([33] * 16 + [E1] * 16 + [38] * 16, 120), FULL, {}),
        "bagli": (line(walk, 100, length=1.0), FULL, {"decay": 1.0}),
        "kesik": (line(walk, 120, length=0.4), FULL, {}),
        "onaltilik_120": (line(riff, 120, 4), FULL, {}),
        "onaltilik_140": (line(riff, 140, 4), WEAK, {}),
        "onaltilik_160": (line(riff, 160, 4), FULL, {}),
        "pes": (line(low, 100), FULL, {}),
        "pes_zayif": (line(low, 100), WEAK, {}),
        "gurultulu": (line(walk, 110), FULL, {"noise": 0.02}),  # -20 dB dolayı
        "akortsuz_+30": (line(walk, 110), FULL, {"cents": 30}),
        "akortsuz_-40": (line(walk, 110), FULL, {"cents": -40}),
    }


VOWEL = (0.6, 1.0, 0.7, 0.35, 0.3, 0.2, 0.1)


def melody(vibrato=0.0, glide=0.0, cents=0.0, gaps=True, seed=5):
    """Şarkı benzeri ezgi: vibrato (yarım ton) ve notadan notaya kayma (saniye)."""
    rng = np.random.default_rng(seed)
    scale = [57, 59, 60, 62, 64, 65, 67, 69, 71, 72]
    truth, parts, at, index = [], [np.zeros(int(0.3 * RATE))], 0.3, 4
    previous = None
    for k in range(32):
        move = int(rng.choice([-2, -1, 1, 2]))
        index = index - move if not 0 <= index + move < len(scale) else index + move
        seconds = float(rng.choice([0.25, 0.4, 0.6, 0.9]))
        rest = 0.12 if gaps and k % 4 == 3 else 0.0
        count = int((seconds - rest) * RATE)
        time = np.arange(count) / RATE
        curve = np.full(count, float(scale[index]))
        if glide and previous is not None:
            curve += (previous - scale[index]) * np.clip(1 - time / glide, 0, 1)
        curve += vibrato * np.sin(2 * np.pi * 5.5 * time) * np.clip((time - 0.15) / 0.1, 0, 1)
        part = tone(hz(curve, cents), count / RATE, VOWEL, 0.3, 0.02)
        parts += [0.2 * part[:count], np.zeros(int(seconds * RATE) - count)]
        truth.append((at, seconds - rest, scale[index]))
        at += int(seconds * RATE) / RATE
        previous = None if rest else scale[index]
    out = np.concatenate([*parts, np.zeros(RATE // 2)])
    out += np.random.default_rng(0).normal(0, 5e-4, len(out))
    return out.astype(np.float32), truth


def melody_cases():
    return {
        "duz": melody(),
        "vibrato_50": melody(vibrato=0.5),
        "vibrato_100": melody(vibrato=1.0),
        "kayma": melody(vibrato=0.4, glide=0.06, seed=6),
        "akortsuz_+30": melody(vibrato=0.4, cents=30, seed=7),
        "bagli": melody(vibrato=0.3, gaps=False, seed=8),
    }


def drum_pattern(bpm=120, bars=8, start=0.25):
    """Rock ritmi; ``{parça: zamanlar}``."""
    step = 60 / bpm / 4
    rows = {
        "kick": (0, 7, 8, 10),
        "snare": (4, 12),
        "hihat": range(0, 16, 2),
        "low_tom": (),
        "mid_tom": (),
        "cymbals": (),
    }
    out = {name: [] for name in rows}
    for bar in range(bars):
        for name, places in rows.items():
            if bar % 4 == 3:
                places = {"low_tom": (13, 15), "mid_tom": (12, 14)}.get(name, places)
            if bar % 4 == 0 and name == "cymbals":
                places = (0,)
            out[name] += [start + (bar * 16 + p) * step for p in places]
    return out


def drum_audio(pattern, seconds):
    out = {n: hits(pattern[n], n, seconds) for n in ("kick", "snare", "hihat", "cymbals")}
    out["toms"] = hits(pattern["low_tom"], "low_tom", seconds) + hits(
        pattern["mid_tom"], "mid_tom", seconds
    )
    return out


MAJOR, MINOR = (0, 4, 7), (0, 3, 7)
# Ölçü başına (kök, tür); ton merkezine göre
PROGRESSIONS = {
    "major": [(0, MAJOR), (5, MAJOR), (7, MAJOR), (0, MAJOR), (9, MINOR), (5, MAJOR), (7, MAJOR), (0, MAJOR)],
    "minor": [(0, MINOR), (5, MINOR), (7, MAJOR), (0, MINOR), (8, MAJOR), (5, MINOR), (7, MAJOR), (0, MINOR)],
    # Dizinin yalnız doğal sesleri: ilgili majörle aynı sesler, merkez farklı
    "natural_minor": [(0, MINOR), (8, MAJOR), (10, MAJOR), (0, MINOR), (5, MINOR), (0, MINOR), (10, MAJOR), (0, MINOR)],
    "relative_major": [(0, MAJOR), (9, MINOR), (5, MAJOR), (7, MAJOR)] * 2,
}  # fmt: skip


def song(tonic, kind, bpm, cents=0.0, repeats=3, start=0.2, meter=4):
    """``(davulsuz karışım, davul, bas)``: ölçü başına bir akor, rock ritmi."""
    beat = 60 / bpm
    chords, bass = [], []
    progression = PROGRESSIONS[kind] * repeats
    for bar, (root, shape) in enumerate(progression):
        for k in range(meter):
            at = start + (bar * meter + k) * beat
            chords += [(at, 0.9 * beat, 48 + (tonic + root + s) % 12) for s in shape]
            bass.append((at, 0.9 * beat, 28 + (tonic + root - 4) % 12))
    seconds = start + len(progression) * meter * beat + 1
    tones = (1.0, 0.5, 0.35, 0.2, 0.2)
    harmonic = render(chords, tones, cents, tail=1)
    low = render(bass, FULL, cents, tail=1)
    size = int(seconds * RATE)

    def fit(x):
        return np.pad(x, (0, max(0, size - len(x))))[:size]

    bars = len(progression)
    starts = [start + bar * meter * beat for bar in range(bars)]
    back = (1, 3) if meter == 4 else (1, 2)
    snare = [s + b * beat for s in starts for b in back]
    kicks = [s + b * beat for s in starts for b in ((0, 2) if meter == 4 else (0,))]
    hats = [s + k * beat / 2 for s in starts for k in range(2 * meter)]
    drums = (
        hits(kicks, "kick", seconds)
        + hits(snare, "snare", seconds)
        + hits(hats, "hihat", seconds, gain=0.2)
    )
    harmonic, low = fit(harmonic), fit(low)
    return harmonic + low, fit(drums), low
