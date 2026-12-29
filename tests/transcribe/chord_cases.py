"""Akor sınamaları: akorları bilinen yapay eşlikler ve süreyle tartılmış ölçüler."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from note_synth import RATE, hz, tone

from stemlab.transcribe import Chord, Note, SongInfo
from stemlab.transcribe.chords import QUALITIES

GUITAR = (1.0, 0.6, 0.45, 0.3, 0.2, 0.12, 0.08)
BASS = (1.0, 0.6, 0.4, 0.25, 0.15, 0.1)
STYLES = ("tutulan", "vurulan", "arpej")
VOICINGS = ("dar", "çevrim", "yayık")


@dataclass(frozen=True)
class Truth:
    beat: float
    beats: float
    root: int
    quality: str
    bass: int | None = None


def sequence(items, beats=4) -> list[Truth]:
    """``(kök, tür[, vuruş[, bas]])`` dizisini art arda koyar."""
    out, at = [], 0
    for root, quality, *rest in items:
        size = rest[0] if rest else beats
        out.append(Truth(at, size, root, quality, rest[1] if len(rest) > 1 else None))
        at += size
    return out


def pitches(root: int, quality: str, voicing: str) -> list[int]:
    """Akorun sesleri (MIDI), La2 dolayından başlayarak."""
    low = 45 + (root - 9) % 12
    close = [low + s for s in QUALITIES[quality].steps]
    if voicing == "dar":
        return [*close, low + 12]
    if voicing == "çevrim":  # kök üstte
        return [*close[1:], low + 12, close[1] + 12]
    return [low, *(p + 12 for p in close[2:]), *(p + 12 for p in close[1:2]), low + 12]


def accompaniment(
    truth, bpm=100, style="vurulan", voicing="dar", cents=0.0, drive=0.0, bass=True,
    melody=0.0, noise=1e-3, seed=0,
):  # fmt: skip
    """``(ses, bas notaları)``: ses, ayrılmış kanallardaki gibi bas sızıntısı (-20 dB) taşır.

    ``melody`` akorun üstünde akor dışı sesler de çalan ezgidir.
    """
    beat = 60 / bpm
    total = int((max(t.beat + t.beats for t in truth) * beat + 0.3) * RATE)
    rng = np.random.default_rng(seed)
    out, low, notes = np.zeros(total), np.zeros(total), []

    def add(target, start, seconds, pitch, gain, shape, decay):
        part = gain * tone(hz(pitch, cents), seconds, shape, decay)
        at = int(start * RATE)
        part = part[: max(0, total - at)]
        target[at : at + len(part)] += part

    for item in truth:
        begin, length = item.beat * beat, item.beats * beat
        chosen = pitches(item.root, item.quality, voicing)
        if style == "tutulan":
            for pitch in chosen:
                add(out, begin, length, pitch, 0.12, GUITAR, 0.4)
        elif style == "vurulan":
            for k in range(round(2 * item.beats)):
                for order, pitch in enumerate(chosen if k % 2 == 0 else chosen[::-1]):
                    start = begin + k * beat / 2 + 0.012 * order
                    add(out, start, 0.48 * beat, pitch, 0.12, GUITAR, 3.0)
        else:
            for k in range(round(4 * item.beats)):
                pitch = chosen[k % len(chosen)]
                rest = min(length - k * beat / 4, 1.2 * beat)
                add(out, begin + k * beat / 4, rest, pitch, 0.18, GUITAR, 2.0)
        if bass:
            pitch = 28 + ((item.root if item.bass is None else item.bass) - 4) % 12
            for k in range(round(item.beats)):
                add(low, begin + k * beat, 0.9 * beat, pitch, 0.25, BASS, 1.5)
                notes.append(Note(begin + k * beat, 0.9 * beat, pitch))
    if drive:
        out = np.tanh(drive * out) * 0.25
    if melody:
        scale = np.array([0, 2, 4, 5, 7, 9, 11, 12, 14, 16])
        place = 4
        for k in range(int(2 * max(t.beat + t.beats for t in truth))):
            place = int(np.clip(place + rng.integers(-2, 3), 0, 9))
            add(out, k * beat / 2, 0.48 * beat, 72 + scale[place], melody, GUITAR, 1.5)
    out = out + 0.1 * low + rng.normal(0, noise, total)
    return out.astype(np.float32), notes if bass else None


def grid(truth, bpm, cents=0.0, tonic=0, mode="major") -> SongInfo:
    count = int(max(t.beat + t.beats for t in truth)) + 2
    beats = tuple(60 / bpm * k for k in range(count))
    return SongInfo(bpm, beats, tonic=tonic, mode=mode, tuning_cents=cents)


def third(quality: str) -> str:
    return QUALITIES[quality].base or "sus"


def recall(found: list[Chord], truth: list[Truth], bpm: float) -> dict[str, float]:
    """Süreyle tartılmış doğru akor payı: kök, majör/minör (sus hariç), tam ad."""
    step = 60 / bpm / 8
    right = dict.fromkeys(("root", "majmin", "exact"), 0.0)
    total = dict.fromkeys(right, 0)
    for item in truth:
        for k in range(round(8 * item.beats)):
            at = item.beat * 60 / bpm + (k + 0.5) * step
            chord = next(c for c in found if c.start <= at < c.end + 1e-6)
            same = chord.root == item.root
            for level, counted, good in (
                ("root", True, same),
                ("majmin", third(item.quality) != "sus", chord.base == third(item.quality)),
                ("exact", True, chord.quality == item.quality),
            ):
                total[level] += counted
                right[level] += counted and same and good
    return {level: right[level] / max(1, total[level]) for level in right}


def late_changes(found: list[Chord], truth: list[Truth], bpm: float) -> tuple[int, int, int]:
    """``(kaçan, fazla, tüm)`` akor değişimi; bir vuruştan yakın olan eşleşir."""
    beat = 60 / bpm
    wanted = [t.beat * beat for t in truth[1:]]
    seen = [c.start for c in found[1:] if c.start < (truth[-1].beat + truth[-1].beats) * beat - 0.1]
    missing = sum(all(abs(s - w) > beat + 0.01 for s in seen) for w in wanted)
    extra = sum(all(abs(s - w) > beat + 0.01 for w in wanted) for s in seen)
    return missing, extra, len(wanted)
