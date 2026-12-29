"""Akorların yazıya dökülmesi: ölçü ölçü akor çizelgesi, sık diziler, MIDI için akor sesleri."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence

from .chords import SURE, Chord, merge, simplify
from .types import Note, QuantizedNote, SongInfo

_BARS_PER_LINE = 4
_LOW = 48  # akor izinin en pes kökü (Do3)


def bars_of(chords: Sequence[Chord], info: SongInfo) -> list[list[Chord | None]]:
    """Ölçü başına vuruş vuruş akor; ``None`` önceki vuruşun akorunun sürdüğünü gösterir.

    Akor her ölçünün başında yeniden yazılır. Eksik ilk ölçü kendi vuruşları kadardır.
    """
    count = sum(c.beats for c in chords)
    owner = {k: c for c in chords for k in range(c.beat, c.beat + c.beats)}
    edges = [0] if info.downbeat else []
    edges += range(info.downbeat, max(count, info.downbeat + 1), info.beats_per_bar)
    out = []
    for start, end in itertools.pairwise([*edges, edges[-1] + info.beats_per_bar]):
        row = [owner[k] for k in range(start, min(end, count))]
        if row:
            out.append([c if k == 0 or c is not row[k - 1] else None for k, c in enumerate(row)])
    return out


def frequent_progression(
    chords: Sequence[Chord], info: SongInfo, sizes: Sequence[int] = (2, 4, 8)
) -> tuple[list[list[Chord]], int] | None:
    """En çok yinelenen 2, 4 ya da 8 ölçülük dizi (ölçü ölçü sade akorlar) ve kaç kez geçtiği."""
    bars = [b for b in bars_of(simplify(chords), info) if len(b) == info.beats_per_bar]
    keys = [tuple((k, c.root, c.base) for k, c in enumerate(b) if c) for b in bars]
    best: tuple[int, int, int] | None = None  # kapladığı ölçü, sayı, yer
    chosen = 0
    for size in sizes:
        counts: Counter = Counter()
        ends: dict = {}
        first: dict = {}
        for k in range(len(keys) - size + 1):
            group = tuple(keys[k : k + size])
            names = {name[1:] for bar in group for name in bar}
            if len(names) < 2 or any(root is None for root, _ in names):
                continue
            if size > 2 and group[: size // 2] == group[size // 2 :]:
                continue  # yarısının yinelenmesi: kısa dizi olarak sayılır
            if k >= ends.get(group, 0):  # örtüşen yinelemeler bir kez sayılır
                counts[group] += 1
                ends[group] = k + size
                first.setdefault(group, k)
        for group, times in counts.items():
            found = (times * size, times, -first[group])
            if times > 1 and (best is None or found > best):
                best, chosen = found, size
    if best is None:
        return None
    return [[c for c in bar if c] for bar in bars[-best[2] : -best[2] + chosen]], best[1]


def durations(
    chords: Sequence[Chord], info: SongInfo, naming: str = "tr"
) -> list[tuple[str, float]]:
    """Farklı akorlar ve toplam süreleri (saniye), uzundan kısaya; "N" sona yazılır."""
    total: Counter = Counter()
    for chord in chords:
        total[label(chord, info, naming, mark=False)] += chord.end - chord.start
    return sorted(total.items(), key=lambda item: (item[0] == "N", -item[1]))


def label(chord: Chord, info: SongInfo, naming: str = "tr", mark: bool = True) -> str:
    """Çizelgedeki ad; kuşkulu ayrıntı "?" ile işaretlenir."""
    return chord.name(info, naming) + ("?" if mark and not chord.sure else "")


def chord_chart(song: str, chords: Sequence[Chord], info: SongInfo, naming: str = "tr") -> str:
    """Okunur akor çizelgesi: her satırda dört ölçü, satır başında ölçü numarası ve zaman."""
    guess = " (tahmin)" if info.meter_is_guess else ""
    lines = [
        f"{song} - akorlar",
        f"Ton: {info.key} · {info.tempo:.1f} vuruş/dk · {info.beats_per_bar}/4 ölçü{guess}",
    ]
    if found := frequent_progression(chords, info):
        row, times = found
        names = " | ".join(" ".join(c.name(info, naming) for c in bar) for bar in row)
        lines.append(f"En sık dizi (sade adlarla): | {names} | (x{times})")
    names = ", ".join(f"{n} {s:.0f} sn" for n, s in durations(chords, info, naming) if s >= 0.5)
    lines += [f"Akorlar: {names}", "", "Nokta: akor o vuruşta sürüyor. N: belirgin akor yok."]
    if any(not c.sure for c in chords):
        lines.append(
            f'"?": ayrıntısı kuşkulu akor (güven %{100 * SURE:.0f} altında); sade hâli '
            "(majör/minör) daha güvenilirdir."
        )
    lines.append("")
    bars = bars_of(chords, info)
    cells = [[label(c, info, naming) if c else "." for c in bar] for bar in bars]
    width = max((sum(map(len, c)) + len(c) - 1 for c in cells), default=0)
    first = 0 if info.downbeat else 1  # eksik ölçü 0 numaradır
    starts = info.measure_starts
    digits = len(str(len(cells) + first))
    # Eksik ölçü tek başına durur; sonrası dörder dörder gider.
    edges = [*([0] if info.downbeat else []), *range(1 - first, len(cells), _BARS_PER_LINE)]
    for a, b in itertools.pairwise([*edges, len(cells)]):
        at = max(0.0, starts[a])
        body = " | ".join(" ".join(cell).ljust(width) for cell in cells[a:b])
        lines.append(f"{a + first:>{digits}}  {int(at // 60)}:{at % 60:04.1f}  | {body} |")
    return "\n".join(lines) + "\n"


def written(chords: Sequence[Chord]) -> list[Chord]:
    """Notaya ve MIDI'ye yazılacak akorlar: kuşkulu ayrıntı yerine sade ad."""
    return merge([c if c.sure else c.settled() for c in chords])


def chord_notes(chords: Sequence[Chord], grid: int = 16) -> list[QuantizedNote]:
    """Akorların blok sesleri; bas sesi (varsa çevrimin sesi) bir oktav altta."""
    per_beat, out = grid // 4, []
    for chord in chords:
        if chord.root is None:
            continue
        root = _LOW + chord.root
        pitches = [root + (tone - chord.root) % 12 for tone in chord.tones]
        pitches.append(_LOW - 12 + (chord.root if chord.bass is None else chord.bass))
        for pitch in pitches:
            note = Note(chord.start, chord.end - chord.start, pitch, 70, chord.confidence)
            out.append(QuantizedNote(chord.beat * per_beat, chord.beats * per_beat, grid, note))
    return out
