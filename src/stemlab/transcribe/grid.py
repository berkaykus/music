"""Notaları vuruş ızgarasına oturtma, ızgara uyumu ölçümü, bas ve gitar tabının metni."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .types import Note, QuantizedNote, SongInfo, parse_pitch, pitch_name

GRIDS = (8, 16, 32)
TOGETHER = 0.05  # bu süre içinde başlayan notalar tek akordur (saniye)
STANDARD = ("E1", "A1", "D2", "G2")
# Mi1'in altına inen parçada sırayla denenen akortlar
_LOWER_TUNINGS = (("D1", "A1", "D2", "G2"), ("B0", "E1", "A1", "D2", "G2"))
_FRETS = 20


def quantize(
    notes: Sequence[Note], info: SongInfo, grid: int = 16, chords: bool = False
) -> list[QuantizedNote]:
    """Notaları ızgaraya oturtur; özgün zamanlar ``note`` içinde kalır.

    Kanalın tümünün ızgaraya göre sabit gecikmesi (bas ve vokalde 10-20 ms olağandır) önce
    çıkarılır. Aynı adıma düşen aynı perdeden biri (gürlük ve süreye göre) kalır. ``chords``:
    neredeyse birlikte başlayan notalar (gitarda tel tel taranan akor) aynı adıma oturur.
    """
    if grid not in GRIDS:
        raise ValueError(f"Izgara 8, 16 ya da 32 olmalı: {grid}")
    if not notes:
        return []
    per_beat = grid // 4
    late = _lateness(notes, info, per_beat)
    begins = np.array([n.start for n in notes])
    if chords:
        begins = _chord_starts(begins, min(TOGETHER, 0.6 * 60 / info.tempo / per_beat))
    start = np.round(info.position(begins - late) * per_beat).astype(int)
    end = np.round(info.position([n.end - late for n in notes]) * per_beat).astype(int)
    best: dict[tuple[int, int], QuantizedNote] = {}
    for note, a, b in zip(notes, np.maximum(start, 0), end, strict=True):
        item = QuantizedNote(int(a), max(1, int(b - a)), grid, note)
        old = best.get((item.step, item.pitch))
        if old is None or _weight(item) > _weight(old):
            best[item.step, item.pitch] = item
    return sorted(best.values(), key=lambda n: (n.step, n.pitch))


def _chord_starts(starts: np.ndarray, window: float) -> np.ndarray:
    """Her notanın başlangıcı yerine, akorunun ortanca başlangıcı."""
    out = starts.copy()
    order = np.argsort(starts, kind="stable")
    first = 0
    for k in range(1, len(order) + 1):
        if k == len(order) or starts[order[k]] - starts[order[first]] > window:
            out[order[first:k]] = np.median(starts[order[first:k]])
            first = k
    return out


def _lateness(notes: Sequence[Note], info: SongInfo, per_beat: int) -> float:
    """Kanalın ızgaraya göre ortak gecikmesi (saniye); vuruşlar dağınıksa 0."""
    if len(notes) < 16:
        return 0.0
    angle = 2 * np.pi * info.position([n.start for n in notes]) * per_beat
    mean = np.exp(1j * angle).mean()
    if abs(mean) < 0.3:
        return 0.0
    step = 60 / info.tempo / per_beat
    return float(np.clip(np.angle(mean) / (2 * np.pi) * step, -0.03, 0.03))


def monophonic(notes: Sequence[QuantizedNote]) -> list[QuantizedNote]:
    """Aynı adımda tek nota bırakır, uzayan notayı sonrakinin başında keser."""
    best: dict[int, QuantizedNote] = {}
    for item in notes:
        if item.step not in best or _weight(item) > _weight(best[item.step]):
            best[item.step] = item
    line = [best[step] for step in sorted(best)]
    out = []
    for k, item in enumerate(line):
        room = line[k + 1].step - item.step if k + 1 < len(line) else item.steps
        out.append(QuantizedNote(item.step, min(item.steps, room), item.grid, item.note))
    return out


def legible(notes: Sequence[QuantizedNote]) -> list[QuantizedNote]:
    """Çok sesli bir portenin okunur süreleri: her adımdaki notalar tek akor olur.

    Akor sonraki başlangıçta kesilir; ondan az önce biten akor ona kadar uzatılır ki porte
    onaltılık suslarla dolmasın. Öbür bitişler sekizliğe yuvarlanır.
    """
    groups: dict[int, list[QuantizedNote]] = {}
    for item in notes:
        groups.setdefault(item.step, []).append(item)
    steps = sorted(groups)
    out = []
    for step, following in itertools.zip_longest(steps, steps[1:]):
        beat = groups[step][0].grid // 4
        size = max(n.steps for n in groups[step])
        half = max(1, beat // 2)
        size = -(-(step + size) // half) * half - step
        if following is not None:
            gap = following - step
            if size >= gap - half or gap <= beat and 2 * size >= gap:
                size = gap
        out += [QuantizedNote(n.step, size, n.grid, n.note) for n in groups[step]]
    return out


def _weight(item: QuantizedNote) -> float:
    return item.note.duration * item.note.confidence * item.note.velocity


def grid_error(notes: Sequence[Note], info: SongInfo, per_beat: int = 4) -> np.ndarray:
    """Nota başlangıçlarının en yakın ızgara noktasına işaretli uzaklığı (saniye)."""
    if not notes:
        return np.zeros(0)
    times = np.array([n.start for n in notes])
    return times - info.time_at(np.round(info.position(times) * per_beat) / per_beat)


def swings(notes: Sequence[Note], info: SongInfo) -> bool:
    """Vuruşlar üçlemeye (12/8, swing) onaltılıktan belirgin biçimde daha iyi mi oturuyor?"""
    if len(notes) < 16:
        return False
    beat = 60 / info.tempo
    # Aralığa bölünür: sık ızgaraya uzaklık rastgele vuruşta da küçük çıkar.
    straight = np.mean(np.abs(grid_error(notes, info, 4))) * 4 / beat
    triplet = np.mean(np.abs(grid_error(notes, info, 3))) * 3 / beat
    return bool(triplet < 0.7 * straight)


# -- tab ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tab:
    tuning: tuple[str, ...]  # pesten tize
    positions: tuple[tuple[int, int], ...]  # nota başına (tel, perde); tel 1 en tiz teldir


def bass_positions(notes: Sequence[Note | QuantizedNote], tuning: Sequence[str] = STANDARD) -> Tab:
    """Her notaya tel ve perde seçer; el hareketini en aza indiren dizi bulunur.

    Nota ``tuning``'in en pes telinden aşağıdaysa Re'ye indirilmiş ya da 5 telli akort kullanılır.
    """
    tuning = tuple(tuning)
    lowest = min((n.pitch for n in notes), default=127)
    if lowest < min(map(parse_pitch, tuning)):
        for lower in _LOWER_TUNINGS:
            if lowest >= parse_pitch(lower[0]):
                tuning = lower
                break
        else:
            raise ValueError(f"Bas gitarda çalınamayacak kadar pes nota: {pitch_name(lowest)}")
    opens = [parse_pitch(name) for name in tuning]
    count = len(opens)
    costs: list[np.ndarray] = []
    choices: list[list[tuple[int, int, float]]] = []  # tel, perde, elin yeri
    links: list[np.ndarray] = []
    previous: list[tuple[int, int, float]] = []
    for item in notes:
        # Boş tel eli yerinden oynatmaz: önceki el yerlerinin hepsi aday olur.
        hands = sorted({p[2] for p in previous}) or [1.0]
        options = []
        for index, open_pitch in enumerate(opens):
            fret = item.pitch - open_pitch
            if fret == 0:
                options += [(count - index, 0, hand) for hand in hands]
            elif 0 < fret <= _FRETS:
                options.append((count - index, fret, float(fret)))
        if not options:
            raise ValueError(f"Bu akortta çalınamayan nota: {pitch_name(item.pitch)}")
        own = np.array([0.0 if f == 0 else 0.15 * f + (f > 12) for _, f, _ in options])
        if not costs:
            costs.append(own)
            links.append(np.zeros(len(options), dtype=int))
        else:
            move = np.array(
                [
                    [
                        max(0.0, abs(a[2] - b[2]) - 2) + 0.1 * abs(a[2] - b[2])
                        + 0.3 * abs(a[0] - b[0])
                        for b in previous
                    ]
                    for a in options
                ]
            )  # fmt: skip
            total = move + costs[-1]
            links.append(total.argmin(axis=1))
            costs.append(total.min(axis=1) + own)
        choices.append(options)
        previous = options
    path = []
    state = int(costs[-1].argmin()) if costs else 0
    for k in range(len(choices) - 1, -1, -1):
        path.append(choices[k][state][:2])
        state = int(links[k][state])
    return Tab(tuning, tuple(reversed(path)))


def bass_tab(
    notes: Sequence[QuantizedNote],
    info: SongInfo,
    tuning: Sequence[str] = STANDARD,
    bars_per_line: int = 2,
) -> str:
    """Bas tabı metni; bkz. ``tab_text``."""
    line = monophonic(notes)
    return tab_text(line, bass_positions(line, tuning), info, tuning, bars_per_line)


def tab_text(
    line: Sequence[QuantizedNote],
    tab: Tab,
    info: SongInfo,
    tuning: Sequence[str],
    bars_per_line: int = 2,
) -> str:
    """Yazıyla tab: ızgara adımı başına bir sütun, ölçüler ``|`` ile ayrılır.

    ``tuning`` olağan akorttur; ``tab`` başka akorttaysa başlıkta belirtilir.
    """
    names = [name.rstrip("0123456789") for name in tab.tuning][::-1]
    head = f"Akort (pesten tize): {' '.join(tab.tuning)}"
    if tab.tuning != tuple(tuning):
        head += f"  ({' '.join(tuning)} akordunda çalınamayan pes nota var)"
    if not line:
        return head + "\n"
    per_beat = line[0].grid // 4
    bar = info.beats_per_bar * per_beat
    pickup = info.downbeat * per_beat
    # İlk ölçü eksik olabilir: önü boş bırakılarak tam ölçüye tamamlanır.
    lead = -pickup % bar
    bars = (max(n.step for n in line) + lead) // bar + 1
    # İki basamaklı perdeler sığsın diye sütun genişliği tabın tümünde aynıdır.
    width = 1 + max(len(str(fret)) for _, fret in tab.positions)
    cells = [["-" * width] * (bars * bar) for _ in names]
    for item, (string, fret) in zip(line, tab.positions, strict=True):
        cells[string - 1][item.step + lead] = str(fret).ljust(width, "-")
    counts = [" "] * bar
    for beat in range(info.beats_per_bar):
        counts[beat * per_beat] = str(beat + 1)
    ruler = "".join(c.ljust(width) for c in counts)
    first = 0 if lead else 1  # eksik ölçü 0 numaradır
    rows = [head, f"Sütun başına 1/{line[0].grid} nota; üstteki sayılar vuruşlardır.", ""]
    for at in range(0, bars, bars_per_line):
        group = range(at, min(at + bars_per_line, bars))
        seconds = max(0.0, float(info.time_at((at * bar - lead) / per_beat)))
        rows.append(f"Ölçü {at + first}  ({int(seconds // 60)}:{seconds % 60:04.1f})")
        rows.append("   " + " ".join(ruler for _ in group).rstrip())
        for name, cell in zip(names, cells, strict=True):
            body = "|".join("".join(cell[b * bar : (b + 1) * bar]) for b in group)
            rows.append(f"{name:<2}|{body}|")
        rows.append("")
    return "\n".join(rows)
