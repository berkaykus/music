"""MusicXML 4.0 yazımı: tek partili nota sayfası (MuseScore, Guitar Pro, Sibelius açar)."""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from statistics import median

from .chords import QUALITIES, Chord
from .grid import Tab
from .piano import LEFT, RIGHT
from .types import QuantizedNote, SongInfo, parse_pitch, spell

_CLEFS = {
    "treble": ("G", "2"),
    "bass": ("F", "4"),
    "percussion": ("percussion", None),
    "guitar": ("G", "2"),
    "piano": ("G", "2"),  # üst porte; alttaki Fa anahtarıdır
}
_WRITTEN_UP = ("bass", "guitar")  # duyulandan bir oktav yukarı yazılan çalgılar
_PROGRAMS = {"bass": "34", "guitar": "28", "piano": "1"}  # GM, 1'den sayılır
_MIDDLE_C = 60
# Uzunluk (otuz ikilik sayısı): (ad, nokta)
_TYPES = {
    32: ("whole", 0), 24: ("half", 1), 16: ("half", 0), 12: ("quarter", 1), 8: ("quarter", 0),
    6: ("eighth", 1), 4: ("eighth", 0), 3: ("16th", 1), 2: ("16th", 0), 1: ("32nd", 0),
}  # fmt: skip
# GM numarası: (portedeki yer, nota başı, ad)
_DRUMS = {
    36: ("F", 4, None, "Kick"),
    38: ("C", 5, None, "Trampet"),
    42: ("G", 5, "x", "Hi-hat (kapalı)"),
    45: ("A", 4, None, "Pes tom"),
    47: ("D", 5, None, "Orta tom"),
    49: ("A", 5, "x", "Zil"),
    51: ("F", 5, "x", "Ride"),
}


# ``kind`` ile anlatılamayan ek sesler: (derece, değişim)
_ADDED = {"add9": ((9, 0),), "madd9": ((9, 0),), "7sus4": ((7, -1),)}


def write_musicxml(
    path: str | Path,
    part_name: str,
    notes: Sequence[QuantizedNote],
    info: SongInfo,
    clef: str = "treble",
    tab: Tab | None = None,
    title: str = "",
    chords: Sequence[Chord] = (),
    hands: Sequence[int] = (),
) -> None:
    """Notaları ölçülere bölüp yazar; ölçü çizgisini aşan nota bağla sürer.

    ``bass`` ve ``guitar`` çalgının geleneğiyle, duyulandan bir oktav yukarı yazılır.
    ``piano`` iki portelidir; ``hands`` her notanın portesini verir (``piano.split_hands``).
    ``treble`` anahtarı pes seste (erkek vokali) sekizlidir: notalar ek çizgilere yığılmaz.
    ``tab`` verilirse (``notes`` ile aynı sırada) akort, tel ve perde numaraları eklenir.
    ``chords`` portenin üstüne akor simgesi olarak yazılır.
    """
    if clef not in _CLEFS:
        raise ValueError(f"Bilinmeyen anahtar: {clef}")
    if tab is not None and len(tab.positions) != len(notes):
        raise ValueError("Tab ile notaların sayısı farklı.")
    if (clef == "piano") != bool(hands) and notes or hands and len(hands) != len(notes):
        raise ValueError("Piyano notalarının ve yalnız onların eli belirtilir.")
    grid = notes[0].grid if notes else 16
    per_beat = grid // 4
    bar = info.beats_per_bar * per_beat
    pickup = info.downbeat * per_beat

    root = ET.Element("score-partwise", version="4.0")
    if title:
        ET.SubElement(ET.SubElement(root, "work"), "work-title").text = title
    entry = ET.SubElement(ET.SubElement(root, "part-list"), "score-part", id="P1")
    ET.SubElement(entry, "part-name").text = part_name
    if clef == "percussion":
        used = sorted({n.pitch for n in notes})
        for pitch in used:
            instrument = ET.SubElement(entry, "score-instrument", id=f"P1-I{pitch}")
            ET.SubElement(instrument, "instrument-name").text = _drum(pitch)[3]
        for pitch in used:
            midi = ET.SubElement(entry, "midi-instrument", id=f"P1-I{pitch}")
            ET.SubElement(midi, "midi-channel").text = "10"
            ET.SubElement(midi, "midi-unpitched").text = str(pitch + 1)
    else:
        instrument = ET.SubElement(entry, "score-instrument", id="P1-I1")
        ET.SubElement(instrument, "instrument-name").text = part_name
        midi = ET.SubElement(entry, "midi-instrument", id="P1-I1")
        ET.SubElement(midi, "midi-program").text = _PROGRAMS.get(clef, "54")
    part = ET.SubElement(root, "part", id="P1")

    # Porte başına (numarası, notaların sıraları); tek portede numara yazılmaz
    staves: list[tuple[int, list[int]]] = [(0, list(range(len(notes))))]
    if clef == "piano":
        staves = [(hand, [k for k, h in enumerate(hands) if h == hand]) for hand in (RIGHT, LEFT)]
    layers = [(staff, _pieces(notes, chosen, pickup, bar, per_beat)) for staff, chosen in staves]
    symbols = {c.beat * per_beat: c for c in _changes(chords)}
    end = max((n.step + n.steps for n in notes), default=0)
    bars = max(1, -(-max(0, end - pickup) // bar))
    spans = [(0, pickup)] if pickup else []
    spans += [(pickup + k * bar, bar) for k in range(bars)]
    for index, (start, length) in enumerate(spans):
        number = index if pickup else index + 1
        measure = ET.SubElement(part, "measure", number=str(number))
        if pickup and index == 0:
            measure.set("implicit", "yes")
        if index == 0:
            low = clef == "treble" and notes and median(n.pitch for n in notes) < _MIDDLE_C
            _attributes(measure, info, per_beat, clef, tab.tuning if tab else (), low)
        for staff, pieces in layers:
            if staff == LEFT:
                ET.SubElement(ET.SubElement(measure, "backup"), "duration").text = str(length)
            above = {} if staff == LEFT else symbols
            for at, size, group, tied_from, tied_to in pieces.get(
                start, [(start, length, [], 0, 0)]
            ):
                changes = [step for step in range(at, at + size) if step in above]
                if group:
                    for step in changes:
                        _harmony(measure, above[step], info, step - at)
                    for order, k in enumerate(group):
                        position = tab.positions[k] if tab else None
                        _note(
                            measure, notes[k], size, per_beat, info, clef, order > 0, tied_from,
                            tied_to, position, staff,
                        )  # fmt: skip
                else:
                    # Sus, akor değişiminde bölünür: her simge bir işaretin başına gelsin.
                    for a, b in itertools.pairwise(sorted({at, *changes, at + size})):
                        if a in above:
                            _harmony(measure, above[a], info, 0)
                        for piece in _split(a - start, b - a, length, per_beat):
                            _rest(measure, piece, per_beat, piece == length, staff)
    ET.indent(root)
    text = ET.tostring(root, encoding="unicode")
    Path(path).write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        f'"http://www.musicxml.org/dtds/partwise.dtd">\n{text}\n',
        encoding="utf-8",
    )


def _changes(chords: Sequence[Chord]) -> list[Chord]:
    """Adı bir öncekinden farklı akorlar; baştaki akorsuz bölüm yazılmaz."""
    out: list[Chord] = []
    before: tuple = (None, "N", None)
    for chord in chords:
        name = (chord.root, chord.quality, chord.bass)
        if name != before:
            out.append(chord)
        before = name
    return out


def _harmony(measure, chord: Chord, info: SongInfo, offset: int) -> None:
    """Akor simgesi; ``offset`` ardından gelen notanın başına göre yeridir."""
    element = ET.SubElement(measure, "harmony", placement="above")
    root = ET.SubElement(element, "root")
    if chord.root is None:  # kural gereği bir kök yazılır, gösterilmez
        ET.SubElement(root, "root-step", text="").text = "C"
        ET.SubElement(element, "kind", text="N.C.").text = "none"
    else:
        _harmony_tone(root, "root", chord.spelled(info))
        quality = QUALITIES[chord.quality]
        ET.SubElement(element, "kind", text=quality.suffix).text = quality.kind
        if chord.bass is not None:
            _harmony_tone(ET.SubElement(element, "bass"), "bass", chord.spelled(info, chord.bass))
        for value, alter in _ADDED.get(chord.quality, ()):
            # Ad "text" içinde tamdır; dereceyi ayrıca basan program onu yinelerdi.
            degree = ET.SubElement(element, "degree", {"print-object": "no"})
            ET.SubElement(degree, "degree-value").text = str(value)
            ET.SubElement(degree, "degree-alter").text = str(alter)
            ET.SubElement(degree, "degree-type").text = "add"
    if offset:
        ET.SubElement(element, "offset").text = str(offset)


def _harmony_tone(parent, name: str, spelled: tuple[str, int]) -> None:
    letter, alter = spelled
    ET.SubElement(parent, f"{name}-step").text = letter
    if alter:
        ET.SubElement(parent, f"{name}-alter").text = str(alter)


def _drum(pitch: int) -> tuple[str, int, str | None, str]:
    return _DRUMS.get(pitch, ("C", 5, None, f"Vurmalı {pitch}"))


def _pieces(notes, chosen: Sequence[int], pickup: int, bar: int, per_beat: int) -> dict[int, list]:
    """Bir portenin (``chosen``) ölçü başına parçaları.

    Parça: ``(yer, uzunluk, nota sıraları, öncekine bağlı, sonrakine bağlı)``.

    Aynı adımda başlayan notalar akor olur; nota bir sonraki başlangıçta kesilir. Boş liste sustur.
    """
    groups: dict[int, list[int]] = {}
    for k in chosen:
        groups.setdefault(notes[k].step, []).append(k)
    starts = sorted(groups)
    out: dict[int, list] = {}
    now = 0

    def bar_of(step: int) -> tuple[int, int]:
        if step < pickup:
            return 0, pickup
        first = pickup + (step - pickup) // bar * bar
        return first, first + bar

    def add(step: int, stop: int, group: list[int]) -> None:
        begin = step
        while step < stop:
            first, limit = bar_of(step)
            inside = min(stop, limit) - step
            sizes = _split(step - first, inside, limit - first, per_beat) if group else [inside]
            for size in sizes:
                out.setdefault(first, []).append(
                    (step, size, group, step > begin, bool(group) and step + size < stop)
                )
                step += size

    for index, step in enumerate(starts):
        add(now, step, [])
        stop = step + max(notes[k].steps for k in groups[step])
        if index + 1 < len(starts):
            stop = min(stop, starts[index + 1])
        add(step, stop, groups[step])
        now = stop
    add(now, bar_of(max(now - 1, 0))[1], [])
    return out


def _split(at: int, size: int, bar: int, per_beat: int) -> list[int]:
    """Uzunluğu tek nota işaretiyle yazılabilen, vuruşları görünür bırakan parçalara böler."""
    if at == 0 and size == bar and (size * 8 // per_beat in _TYPES):
        return [size]
    out = []
    while size:
        inside = at % per_beat
        if inside:  # vuruşun ortasında başlayan nota önce vuruşu tamamlar
            limit = min(size, per_beat - inside)
        else:
            limit = min(size, bar - at)
            # Tam vuruşta başlayan: iki vuruşluk ve üstü ölçünün yarısına göre bölünür
            if at // per_beat % 2 and limit > 2 * per_beat:
                limit = per_beat
        piece = next(p for p in range(limit, 0, -1) if p * 8 % per_beat == 0 and p * 8 // per_beat
                     in _TYPES)  # fmt: skip
        out.append(piece)
        at += piece
        size -= piece
    return out


def _attributes(
    measure, info: SongInfo, per_beat: int, clef: str, tuning: Sequence[str], octave_down: bool
) -> None:
    attributes = ET.SubElement(measure, "attributes")
    ET.SubElement(attributes, "divisions").text = str(per_beat)
    if clef != "percussion":
        key = ET.SubElement(attributes, "key")
        ET.SubElement(key, "fifths").text = str(info.fifths)
        ET.SubElement(key, "mode").text = info.mode
    time = ET.SubElement(attributes, "time")
    ET.SubElement(time, "beats").text = str(info.beats_per_bar)
    ET.SubElement(time, "beat-type").text = "4"
    if clef == "piano":
        ET.SubElement(attributes, "staves").text = "2"
    sign, line = _CLEFS[clef]
    element = ET.SubElement(attributes, "clef")
    ET.SubElement(element, "sign").text = sign
    if line:
        ET.SubElement(element, "line").text = line
    if octave_down:
        ET.SubElement(element, "clef-octave-change").text = "-1"
    if clef == "piano":
        element.set("number", str(RIGHT))
        lower = ET.SubElement(attributes, "clef", number=str(LEFT))
        ET.SubElement(lower, "sign").text, ET.SubElement(lower, "line").text = _CLEFS["bass"]
    if tuning:  # tel numaraları ancak akort bilinince tab olarak çizilebilir
        details = ET.SubElement(attributes, "staff-details")
        for line, name in enumerate(tuning, start=1):  # 1: en pes tel
            letter, alter, octave = spell(parse_pitch(name), 0)
            string = ET.SubElement(details, "staff-tuning", line=str(line))
            ET.SubElement(string, "tuning-step").text = letter
            if alter:
                ET.SubElement(string, "tuning-alter").text = str(alter)
            ET.SubElement(string, "tuning-octave").text = str(octave)
    if clef in _WRITTEN_UP:
        transpose = ET.SubElement(attributes, "transpose")
        ET.SubElement(transpose, "diatonic").text = "0"
        ET.SubElement(transpose, "chromatic").text = "0"
        ET.SubElement(transpose, "octave-change").text = "-1"
    direction = ET.SubElement(measure, "direction", placement="above")
    metronome = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
    ET.SubElement(metronome, "beat-unit").text = "quarter"
    ET.SubElement(metronome, "per-minute").text = f"{info.tempo:.0f}"
    ET.SubElement(direction, "sound", tempo=f"{info.tempo:.2f}")


def _length(element, size: int, per_beat: int) -> None:
    name, dots = _TYPES[size * 8 // per_beat]
    ET.SubElement(element, "type").text = name
    for _ in range(dots):
        ET.SubElement(element, "dot")


def _voice(element, staff: int) -> None:
    ET.SubElement(element, "voice").text = str(max(1, staff))


def _staff(element, staff: int) -> None:
    if staff:
        ET.SubElement(element, "staff").text = str(staff)


def _rest(measure, size: int, per_beat: int, whole: bool, staff: int = 0) -> None:
    element = ET.SubElement(measure, "note")
    rest = ET.SubElement(element, "rest")
    ET.SubElement(element, "duration").text = str(size)
    _voice(element, staff)
    if whole:
        rest.set("measure", "yes")
    else:
        _length(element, size, per_beat)
    _staff(element, staff)


def _note(
    measure, note: QuantizedNote, size, per_beat, info, clef, chord, tied_from, tied_to, position,
    staff,
) -> None:  # fmt: skip
    element = ET.SubElement(measure, "note")
    if chord:
        ET.SubElement(element, "chord")
    head = None
    if clef == "percussion":
        letter, octave, head, _ = _drum(note.pitch)
        place = ET.SubElement(element, "unpitched")
        ET.SubElement(place, "display-step").text = letter
        ET.SubElement(place, "display-octave").text = str(octave)
    else:
        letter, alter, octave = spell(note.pitch + (12 if clef in _WRITTEN_UP else 0), info.fifths)
        pitch = ET.SubElement(element, "pitch")
        ET.SubElement(pitch, "step").text = letter
        if alter:
            ET.SubElement(pitch, "alter").text = str(alter)
        ET.SubElement(pitch, "octave").text = str(octave)
    ET.SubElement(element, "duration").text = str(size)
    ties = [kind for kind, on in (("stop", tied_from), ("start", tied_to)) if on]
    for kind in ties:
        ET.SubElement(element, "tie", type=kind)
    if clef == "percussion":
        ET.SubElement(element, "instrument", id=f"P1-I{note.pitch}")
    _voice(element, staff)
    _length(element, size, per_beat)
    if head:
        ET.SubElement(element, "notehead").text = head
    _staff(element, staff)
    if ties or position:
        notations = ET.SubElement(element, "notations")
        for kind in ties:
            ET.SubElement(notations, "tied", type=kind)
        if position and not tied_from:
            technical = ET.SubElement(notations, "technical")
            ET.SubElement(technical, "string").text = str(position[0])
            ET.SubElement(technical, "fret").text = str(position[1])
