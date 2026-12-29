"""Gitar tabı: birlikte çalınan notalara tel ve perde seçimi.

Aynı ses gitarda birkaç yerde çalınabilir; kayıttan hangisinin çalındığı bilinemez. Burada
elin en az yorulacağı yol bulunur: yazılan her akor basılabilir, özgün parmak düzeni olmayabilir.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .grid import Tab
from .types import Note, QuantizedNote, SongInfo, parse_pitch

STANDARD_GUITAR = ("E2", "A2", "D3", "G3", "B3", "E4")
DROP_D = ("D2", "A2", "D3", "G3", "B3", "E4")
FRETS = 22
SPAN = 4  # basılan en pes ve en tiz perde arasındaki en büyük fark
_BEAM = 60

Shape = tuple[tuple[int, int], ...]  # nota başına (açık tel sırası pesten, perde)


@dataclass(frozen=True)
class _Costs:
    """GuitarSet'in 10 kaydında ayarlandı; ölçüm diğer 20 kayıtta yapıldı."""

    height: float = 0.01  # el perdesi başına
    open: float = 0.3  # boş tel başına
    skip: float = 0.6  # arada atlanan tel başına
    stretch: float = 0.3  # dört perdelik alandan taşan perde başına
    fingers: float = 1.0  # dörtten fazla parmak
    move: float = 0.25  # elin kaydığı perde başına
    calm: float = 1.0  # uzun arada kaymanın ucuzlaması


COSTS = _Costs()


def guitar_tuning(notes: Sequence[Note | QuantizedNote]) -> tuple[str, ...]:
    low = parse_pitch(STANDARD_GUITAR[0])
    return DROP_D if any(n.pitch < low for n in notes) else STANDARD_GUITAR


def guitar_tab(
    notes: Sequence[QuantizedNote], info: SongInfo, tuning: Sequence[str] | None = None
) -> tuple[list[QuantizedNote], Tab]:
    """Aynı adımdaki notaları akor sayıp tabını yazar.

    Dönen notalar basılabilenlerdir; tek gitarda birlikte çalınamayan ses listede yer almaz.
    """
    tuning = tuple(tuning or guitar_tuning(notes))
    ordered = sorted(notes, key=lambda n: (n.step, n.pitch))
    groups = [list(g) for _, g in itertools.groupby(ordered, key=lambda n: n.step)]
    chords = [
        (
            float(info.time_at(group[0].step * 4 / group[0].grid)),
            [n.pitch for n in group],
            [n.note.confidence * n.velocity for n in group],
        )
        for group in groups
    ]
    places = finger(chords, tuning)
    pairs = [
        (note, place)
        for group, row in zip(groups, places, strict=True)
        for note, place in zip(group, row, strict=True)
        if place is not None
    ]
    return [note for note, _ in pairs], Tab(tuning, tuple(place for _, place in pairs))


def finger(
    chords: Sequence[tuple[float, Sequence[int], Sequence[float]]],
    tuning: Sequence[str] = STANDARD_GUITAR,
    costs: _Costs = COSTS,
) -> list[list[tuple[int, int] | None]]:
    """Her akorun her notasına ``(tel, perde)``; tel 1 en tiz teldir.

    ``chords``: ``(saniye, perdeler, ağırlıklar)``. Birlikte basılamayan akordan en az ağırlıklı
    notalar çıkarılır; onların yeri ``None`` olur.
    """
    opens = tuple(parse_pitch(name) for name in tuning)
    kept: list[tuple[int, ...]] = []
    layers: list[tuple[list[Shape], np.ndarray, np.ndarray, np.ndarray]] = []
    before = 0.0
    for time, pitches, weights in chords:
        keep = _playable(tuple(pitches), tuple(weights), opens)
        kept.append(keep)
        previous, score = (layers[-1][2], layers[-1][3]) if layers else (np.ones(1), np.zeros(1))
        # Yalnız boş tel çalınırken el (0) önceki yerinde kalır.
        rows = [
            (shape, price, place)
            for shape, price, hand in _options(tuple(pitches[k] for k in keep), opens, costs)
            for place in ((hand,) if hand else np.unique(previous))
        ]
        own, hands = (np.array([row[k] for row in rows], dtype=float) for k in (1, 2))
        ease = 1 + costs.calm * min(time - before, 2.0)
        cost = score + costs.move * np.abs(hands[:, None] - previous) / ease
        link = cost.argmin(axis=1)
        total = cost.min(axis=1) + own
        best = np.argsort(total, kind="stable")[:_BEAM]
        layers.append(([rows[k][0] for k in best], link[best], hands[best], total[best]))
        before = time
    out: list[list[tuple[int, int] | None]] = []
    state = 0
    for (shapes, link, _, _), keep, chord in zip(
        reversed(layers), reversed(kept), reversed(chords), strict=True
    ):
        row: list[tuple[int, int] | None] = [None] * len(chord[1])
        for k, (string, fret) in zip(keep, shapes[state], strict=True):
            row[k] = (len(opens) - string, fret)
        out.append(row)
        state = int(link[state])
    return out[::-1]


def _playable(
    pitches: tuple[int, ...], weights: tuple[float, ...], opens: tuple[int, ...]
) -> tuple[int, ...]:
    """Birlikte basılabilen notaların sıraları."""
    keep = tuple(range(len(pitches)))
    keep = tuple(k for k in keep if _shapes((pitches[k],), opens))
    while not _shapes(tuple(pitches[k] for k in keep), opens):
        ranked = sorted(keep, key=lambda k: weights[k])
        # Önce tek başına çıkarılması yeten en zayıf nota aranır.
        options = [tuple(j for j in keep if j != k) for k in ranked]
        solved = (o for o in options if _shapes(tuple(pitches[j] for j in o), opens))
        keep = next(solved, options[0])
    return keep


@functools.lru_cache(maxsize=4096)
def _shapes(pitches: tuple[int, ...], opens: tuple[int, ...]) -> tuple[Shape, ...]:
    """Akorun bütün basılışları: her nota ayrı telde, basılan perdeler ``SPAN`` içinde."""
    out: list[Shape] = []
    if len(pitches) > len(opens):
        return ()

    def extend(chosen: Shape, low: int, high: int) -> None:
        if len(chosen) == len(pitches):
            out.append(chosen)
            return
        used = {string for string, _ in chosen}
        for string, open_pitch in enumerate(opens):
            fret = pitches[len(chosen)] - open_pitch
            if string in used or not 0 <= fret <= FRETS:
                continue
            a, b = (min(low, fret), max(high, fret)) if fret else (low, high)
            if b - a <= SPAN:
                extend((*chosen, (string, fret)), a, b)

    extend((), FRETS, 0)
    return tuple(out)


@functools.lru_cache(maxsize=4096)
def _options(
    pitches: tuple[int, ...], opens: tuple[int, ...], costs: _Costs
) -> list[tuple[Shape, float, int]]:
    """``(basılış, bedel, el)``: el, işaret parmağının perdesidir; yalnız boş tel varsa 0."""
    out = []
    for shape in _shapes(pitches, opens):
        frets = [fret for _, fret in shape if fret]
        strings = [string for string, _ in shape]
        price = costs.open * (len(shape) - len(frets)) + costs.fingers * (_fingers(shape) > 4)
        if strings:
            price += costs.skip * (max(strings) - min(strings) + 1 - len(strings))
        if not frets:
            out.append((shape, price, 0))
            continue
        for hand in range(max(1, max(frets) - SPAN), min(frets) + 1):
            reach = costs.stretch * max(0, max(frets) - hand - 3)
            out.append((shape, price + costs.height * hand + reach, hand))
    return out


def _fingers(shape: Shape) -> int:
    """Gereken parmak: en pes perdeye, arada boş tel yoksa tek parmak (bare) yeter."""
    fretted = [(string, fret) for string, fret in shape if fret]
    if not fretted:
        return 0
    low = min(fret for _, fret in fretted)
    barred = [string for string, fret in fretted if fret == low]
    inside = any(not fret and min(barred) < string < max(barred) for string, fret in shape)
    return len(fretted) - (0 if inside else len(barred) - 1)
