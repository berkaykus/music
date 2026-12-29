"""Standart MIDI dosyası (tür 1) yazımı."""

from __future__ import annotations

import itertools
import struct
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from .types import Note, QuantizedNote, SongInfo

DIVISION = 480  # dörtlükteki tik
DRUM_TRACKS = ("davul", "drums")
# Parmak bas, insan sesi, temiz elektro gitar, kuyruklu piyano
_PROGRAMS = {"bas": 33, "bass": 33, "vokal": 53, "vocals": 53, "gitar": 27, "piyano": 0}


def write_midi(
    path: str | Path,
    tracks: Mapping[str, Sequence[Note | QuantizedNote]],
    info: SongInfo,
    markers: Sequence[tuple[int, str]] = (),
) -> None:
    """Her kanalı ayrı iz olarak yazar; ``davul`` adlı iz MIDI'nin 10. kanalına gider.

    Tempo haritası kayıttaki vuruşları izler: dosya kayıtla birlikte açılınca hem ölçü
    çizgileri hem ses çakışır. ``Note`` kayıttaki zamanıyla, ``QuantizedNote`` ızgara
    noktasında yazılır. ``markers``: ``(vuruş, metin)`` işaretleri, ör. akor adları.
    """
    signs = [(beat * DIVISION, 1, _meta(6, text.encode("utf-8"))) for beat, text in markers]
    chunks = [_track(_conductor(info) + signs)]
    channels = [c for c in range(16) if c != 9]
    for index, (name, notes) in enumerate(tracks.items()):
        drums = name in DRUM_TRACKS
        channel = 9 if drums else channels[index % len(channels)]
        events = [(0, 0, _meta(3, name.encode("utf-8")))]
        if not drums:
            events.append((0, 1, bytes([0xC0 | channel, _PROGRAMS.get(name, 0)])))
        for start, end, note in _spans(notes, info):
            pitch, velocity = _byte(note.pitch), max(1, _byte(note.velocity))
            # Aynı tikte önce biten nota kapanır, sonra yenisi açılır.
            events.append((start, 3, bytes([0x90 | channel, pitch, velocity])))
            events.append((end, 2, bytes([0x80 | channel, pitch, 0])))
        chunks.append(_track(events))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), DIVISION)
    Path(path).write_bytes(header + b"".join(chunks))


def _byte(value: int) -> int:
    return min(127, max(0, int(value)))


def _spans(
    notes: Sequence[Note | QuantizedNote], info: SongInfo
) -> list[tuple[int, int, Note | QuantizedNote]]:
    """``(başlangıç tiki, bitiş tiki, nota)``; aynı perdedeki nota yinelenirken kapanır."""
    timeline = replace(info, beats=_from_zero(info))
    out: list[tuple[int, int, Note | QuantizedNote]] = []
    last: dict[int, int] = {}  # perde: ``out`` içindeki yeri
    for note in sorted(notes, key=lambda n: n.step if isinstance(n, QuantizedNote) else n.start):
        if isinstance(note, QuantizedNote):
            start, end = note.step * 4 / note.grid, (note.step + note.steps) * 4 / note.grid
        else:
            start, end = timeline.position(note.start), timeline.position(note.end)
        first = max(0, round(float(start) * DIVISION))
        if note.pitch in last:
            begin, stop, old = out[last[note.pitch]]
            if begin == first:
                continue
            out[last[note.pitch]] = (begin, min(stop, first), old)
        last[note.pitch] = len(out)
        out.append((first, max(first + 1, round(float(end) * DIVISION)), note))
    return out


def _from_zero(info: SongInfo) -> tuple[float, ...]:
    """MIDI 0 anında başlar; ilk vuruşun süresi kaydın başına göre kısalır ya da uzar."""
    return (0.0, *info.beats[1:])


def _conductor(info: SongInfo) -> list[tuple[int, int, bytes]]:
    """Tempo, ölçü ve ton olayları."""
    events = [(0, 0, _meta(3, b"Tempo"))]
    events.append((0, 1, _meta(0x59, struct.pack(">bB", info.fifths, info.mode == "minor"))))
    if info.downbeat:  # eksik ölçü
        events.append((0, 1, _meter(info.downbeat)))
    events.append((info.downbeat * DIVISION, 1, _meter(info.beats_per_bar)))
    beats = _from_zero(info)
    last = None
    for index, (a, b) in enumerate(itertools.pairwise(beats)):
        micro = min(0xFFFFFF, max(1, round((b - a) * 1e6)))
        if last is None or abs(micro - last) > 1:
            events.append((index * DIVISION, 1, _meta(0x51, micro.to_bytes(3, "big"))))
            last = micro
    return events


def _meter(beats: int) -> bytes:
    return _meta(0x58, bytes([beats, 2, 24, 8]))


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _variable(len(data)) + data


def _variable(value: int) -> bytes:
    out = [value & 0x7F]
    while value := value >> 7:
        out.append(0x80 | value & 0x7F)
    return bytes(reversed(out))


def _track(events: list[tuple[int, int, bytes]]) -> bytes:
    body, now = bytearray(), 0
    for tick, _, data in sorted(events, key=lambda e: (e[0], e[1])):
        body += _variable(tick - now) + data
        now = tick
    body += _variable(0) + _meta(0x2F, b"")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)
