"""Izgara, tab, MIDI ve MusicXML: yazılan dosya geri okunup karşılaştırılır."""

from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np
import pytest
import soundfile as sf
from note_cases import FULL, RATE, drum_audio, drum_pattern, line, song
from note_synth import render

from stemlab.transcribe import (
    Chord,
    Note,
    SongInfo,
    bass_positions,
    bass_tab,
    monophonic,
    quantize,
    swings,
    transcribe_folder,
    write_midi,
    write_musicxml,
)
from stemlab.transcribe.grid import STANDARD
from stemlab.transcribe.types import parse_pitch


def grid_info(bpm=120.0, first=-0.13, count=80, **options) -> SongInfo:
    beats = tuple(first + 60 / bpm * k for k in range(count))
    return SongInfo(bpm, beats, **{"downbeat": 1, "tonic": 2, "mode": "minor", **options})


def random_line(info, seed=0, count=60, low=28, high=55):
    """Izgara üstünde rastgele tek sesli ezgi; gerçek zamanları ±15 ms oynar."""
    rng = np.random.default_rng(seed)
    step, notes, truth = 1, [], []
    for _ in range(count):
        size = int(rng.choice([1, 2, 3, 4, 5, 7, 12, 18]))
        start, end = info.time_at([step / 4, (step + size) / 4]) + rng.uniform(-0.015, 0.015)
        pitch = int(rng.integers(low, high))
        notes.append(Note(float(start), float(end - start), pitch, int(rng.integers(40, 120))))
        truth.append((step, size, pitch))
        step += size + int(rng.choice([0, 0, 1, 4]))
    return notes, truth


# -- MIDI -------------------------------------------------------------------------------


def read_midi(path):
    """Küçük MIDI okuyucu: iz başına ``(tik, bayt)`` olayları ve iz adları."""
    data = path.read_bytes()
    kind, tracks, division = struct.unpack(">HHH", data[8:14])
    assert (data[:4], kind) == (b"MThd", 1)
    at, out = 14, []
    for _ in range(tracks):
        assert data[at : at + 4] == b"MTrk"
        size = struct.unpack(">I", data[at + 4 : at + 8])[0]
        body, at = data[at + 8 : at + 8 + size], at + 8 + size
        k, tick, events = 0, 0, []

        def variable(k, body=body):
            value = 0
            while True:
                value = value << 7 | body[k] & 0x7F
                k += 1
                if body[k - 1] < 0x80:
                    return value, k

        while k < len(body):
            delta, k = variable(k)
            tick += delta
            if body[k] == 0xFF:
                length, start = variable(k + 2)
                events.append((tick, body[k : k + 2] + body[start : start + length]))
                k = start + length
            else:
                length = 2 if body[k] & 0xF0 == 0xC0 else 3
                events.append((tick, body[k : k + length]))
                k += length
        assert events[-1][1] == b"\xff\x2f"
        out.append(events)
    assert at == len(data)
    return out, division


def midi_seconds(events, division):
    """Tempo olaylarından tik → saniye çevirici."""
    tempo = [(t, int.from_bytes(e[2:], "big") / 1e6) for t, e in events if e[:2] == b"\xff\x51"]

    def seconds(tick):
        total = 0.0
        for k, (start, beat) in enumerate(tempo):
            stop = tempo[k + 1][0] if k + 1 < len(tempo) else tick
            total += max(0, min(tick, stop) - start) / division * beat
        return total

    return seconds


def midi_notes(events):
    on, out = {}, []
    for tick, event in events:
        if event[0] & 0xF0 == 0x90:
            assert event[1] not in on
            on[event[1]] = (tick, event[2])
        elif event[0] & 0xF0 == 0x80:
            start, velocity = on.pop(event[1])
            out.append((start, tick - start, event[1], velocity))
    assert not on
    return sorted(out)


def wobbly_info():
    """Vuruş aralıkları düzensiz kayıt."""
    gaps = 0.5 + 0.03 * np.sin(np.arange(80) / 5)
    beats = tuple(np.r_[-0.2, -0.2 + np.cumsum(gaps)])
    return SongInfo(120, beats, downbeat=2, tonic=3, mode="major")


@pytest.mark.parametrize("info", [grid_info(), wobbly_info()], ids=["sabit", "degisken"])
def test_midi_round_trip(tmp_path, info):
    notes, truth = random_line(info)
    drums = [Note(float(t), 0.1, 36, 100) for t in info.beats[1:40]]
    path = tmp_path / "a.mid"
    write_midi(path, {"bas": quantize(notes, info), "davul": drums}, info)
    tracks, division = read_midi(path)
    assert midi_notes(tracks[1]) == [
        (s * division // 4, d * division // 4, p, n.velocity)
        for (s, d, p), n in zip(truth, notes, strict=True)
    ]
    assert {e[0] & 0x0F for _, e in tracks[2] if e[0] < 0xF0} == {9}
    meta = {bytes(e[1:2]): e[2:] for _, e in tracks[0]}
    assert struct.unpack(">bB", meta[b"\x59"]) == (info.fifths, info.mode == "minor")
    meters = [(t, e[2]) for t, e in tracks[0] if e[1] == 0x58]
    assert meters == [(0, info.downbeat), (info.downbeat * division, 4)]
    # MIDI'deki an kayıttaki anla çakışır
    seconds = midi_seconds(tracks[0], division)
    for (tick, *_), note in zip(midi_notes(tracks[2]), drums, strict=True):
        assert seconds(tick) == pytest.approx(note.start, abs=0.003)
    write_midi(path, {"bas": notes}, info)  # özgün zamanlarla
    raw = midi_notes(read_midi(path)[0][1])
    for (tick, *_), note in list(zip(raw, notes, strict=True))[1:]:
        assert seconds(tick) == pytest.approx(note.start, abs=0.003)


# -- MusicXML ---------------------------------------------------------------------------

_SIZES = {"whole": 4, "half": 2, "quarter": 1, "eighth": Fraction(1, 2), "16th": Fraction(1, 4),
          "32nd": Fraction(1, 8)}  # fmt: skip


def read_musicxml(path, info):
    """``(vuruş, süre, perde)`` notaları; ölçü uzunluğu ve nota işaretleri de denetlenir."""
    root = ET.parse(path).getroot()
    divisions = int(root.findtext(".//divisions"))
    octave = int(root.findtext(".//transpose/octave-change") or 0)
    now, notes, tied = Fraction(0), [], {}
    for measure in root.iterfind("part/measure"):
        begin, last = now, now
        for element in measure.iterfind("note"):
            size = Fraction(int(element.findtext("duration")), divisions)
            if (name := element.findtext("type")) is not None:
                dots = len(element.findall("dot"))
                assert _SIZES[name] * (2 - Fraction(1, 2**dots)) == size
            chord = element.find("chord") is not None
            at = last if chord else now
            if not chord:
                last, now = now, now + size
            if (pitch := element.find("pitch")) is not None:
                base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
                number = base[pitch.findtext("step")] + int(pitch.findtext("alter") or 0)
                number += 12 * (int(pitch.findtext("octave")) + 1 + octave)
            elif element.find("unpitched") is not None:
                number = element.find("instrument").get("id")
            else:
                continue
            ties = {t.get("type") for t in element.iterfind("tie")}
            if "stop" in ties:
                start, old = tied.pop(number)
                at, size = start, old + size
            if "start" in ties:
                tied[number] = (at, size)
            else:
                notes.append((at, size, number))
        wanted = info.downbeat if measure.get("implicit") else info.beats_per_bar
        assert now - begin == wanted, measure.get("number")
    assert not tied
    return sorted(notes), root


@pytest.mark.parametrize("meter", [3, 4])
@pytest.mark.parametrize("grid", [8, 16, 32])
@pytest.mark.parametrize("downbeat", [0, 1, 2])
def test_musicxml_round_trip(tmp_path, meter, grid, downbeat):
    info = grid_info(beats_per_bar=meter, downbeat=downbeat)
    notes, truth = random_line(info, seed=meter)
    placed = monophonic(quantize(notes, info, grid))
    tab = bass_positions(placed)
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Bas", placed, info, clef="bass", tab=tab, title="Şarkı & <ad>")
    found, root = read_musicxml(path, info)
    unit = Fraction(4, grid)
    assert found == [(n.step * unit, n.steps * unit, n.pitch) for n in placed]
    if grid == 16:
        assert [(s * 4, d * 4, p) for s, d, p in found] == truth
    assert root.findtext(".//key/fifths") == "-1"
    assert root.findtext("work/work-title") == "Şarkı & <ad>"
    frets = [(int(t.findtext("string")), int(t.findtext("fret"))) for t in root.iter("technical")]
    assert tuple(frets) == tab.positions
    strings = {  # tel numarası → boş telin perdesi; dizek satırları pesten tize sayılır
        len(tab.tuning) + 1 - int(s.get("line")): s.findtext("tuning-step")
        + s.findtext("tuning-octave")
        for s in root.iterfind(".//staff-details/staff-tuning")
    }
    assert [parse_pitch(strings[s]) + f for s, f in frets] == [n.pitch for n in placed]


@pytest.mark.parametrize(("low", "change"), [(45, "-1"), (64, None)])
def test_low_voice_gets_the_octave_clef(tmp_path, low, change):
    info = grid_info()
    placed = monophonic(quantize(random_line(info, low=low, high=low + 12)[0], info))
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Vokal", placed, info)
    found, root = read_musicxml(path, info)
    assert root.findtext(".//clef/clef-octave-change") == change
    assert [p for *_, p in found] == [n.pitch for n in placed]  # perdeler duyulduğu gibi kalır


def test_musicxml_chord_symbols(tmp_path):
    info = grid_info(120, first=0.0, downbeat=0)
    chords = [
        Chord(0, 1, 2, "min", "min", 5, beat=0, beats=2),
        Chord(1, 2, 9, "maj", "7sus4", beat=2, beats=2),
        Chord(2, 2.5, 9, "maj", "7sus4", beat=4, beats=1),  # aynı ad yinelenmez
        Chord(2.5, 4, 10, "maj", "maj7", beat=5, beats=3),
        Chord(4, 6, None, beat=8, beats=4),
        Chord(6, 8, 7, "min", "m7b5", beat=12, beats=4),
    ]
    notes = quantize([Note(2.0, 2.0, 60), Note(6.0, 2.0, 62)], info)
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Vokal", notes, info, chords=chords)
    found, root = read_musicxml(path, info)  # ölçü uzunlukları bozulmaz
    assert [(at, pitch) for at, _, pitch in found] == [(4, 60), (12, 62)]
    symbols = []
    for number, measure in enumerate(root.iterfind("part/measure")):
        at = 0
        for element in measure:
            if element.tag == "note":
                at += int(element.findtext("duration"))
            elif element.tag == "harmony":
                step = at + int(element.findtext("offset") or 0)
                name = element.findtext("root/root-step") + element.find("kind").get("text")
                symbols.append((number, step / 4, name, element.findtext("bass/bass-step")))
    # Notanın içindeki değişim <offset> taşır; sus ise değişimde bölünür
    assert symbols == [
        (0, 0, "Dm", "F"), (0, 2, "A7sus4", None), (1, 1, "Bmaj7", None),
        (2, 0, "CN.C.", None), (3, 0, "Gm7b5", None),
    ]  # fmt: skip


def test_midi_chord_markers(tmp_path):
    info = grid_info(120, first=0.0, downbeat=0)
    path = tmp_path / "a.mid"
    write_midi(path, {"bas": quantize([Note(0, 1, 40)], info)}, info, [(0, "Rem"), (4, "Fa#m7")])
    data = path.read_bytes()
    assert b"\xff\x06\x03Rem" in data and b"\xff\x06\x05Fa#m7" in data
    assert len(midi_notes(read_midi(path)[0][1])) == 1


def test_measure_starts_match_the_written_measures(tmp_path):
    path = tmp_path / "a.musicxml"
    for info in (wobbly_info(), grid_info(downbeat=0), grid_info(beats_per_bar=3)):
        notes = [Note(t, 0.2, 40, 100) for t in info.measure_starts]
        write_musicxml(path, "Bas", quantize(notes, info), info, clef="bass")
        measures = ET.parse(path).getroot().findall("part/measure")
        assert len(measures) == len(info.measure_starts)
        assert all(m.find("note/pitch") is not None for m in measures)


def test_musicxml_drums_and_empty(tmp_path):
    info = grid_info(120, first=0.0, downbeat=0)
    notes = [Note(k * 0.25, 0.1, 42) for k in range(32)]
    notes += [Note(k * 1.0, 0.1, 36) for k in range(8)] + [Note(k + 0.5, 0.1, 38) for k in range(8)]
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Davul", quantize(notes, info), info, clef="percussion")
    found, root = read_musicxml(path, info)
    assert len(found) == 48
    assert root.findtext(".//clef/sign") == "percussion"
    assert root.find(".//key") is None
    write_musicxml(path, "Vokal", [], info)
    assert read_musicxml(path, info)[0] == []


# -- ızgara ve tab ------------------------------------------------------------------------


def test_quantize_removes_common_delay():
    info = grid_info()
    late = [Note(float(info.time_at(k / 4)) + 0.02, 0.1, 40) for k in range(1, 60)]
    late += [Note(float(info.time_at(k / 4)) + 0.05, 0.1, 40) for k in range(60, 70)]
    assert [n.step for n in quantize(late, info)] == list(range(1, 70))
    assert quantize(late, info)[0].note is late[0]
    with pytest.raises(ValueError, match="Izgara"):
        quantize(late, info, 12)


def test_swing_is_recognised():
    info = grid_info()
    straight = [Note(float(info.time_at(k / 2)), 0.1, 42) for k in range(2, 60)]
    shuffle = [
        Note(float(info.time_at(b + part)), 0.1, 42) for b in range(1, 30) for part in (0, 2 / 3)
    ]
    assert not swings(straight, info)
    assert swings(shuffle, info)


def tab_notes(text, tuning):
    """Tabdan ``(sütun, perde numarası)`` okur."""
    names = [name.rstrip("0123456789") for name in tuning][::-1]
    out, offset = [], 0
    lines = text.splitlines()
    width = None
    for k, row in enumerate(lines):
        if not row.startswith("Ölçü"):
            continue
        if width is None:
            width = lines[k + 1].index("2") - lines[k + 1].index("1")
        rows = lines[k + 2 : k + 2 + len(tuning)]
        assert [r[:2].strip() for r in rows] == names
        body = ["".join(r[3:-1].split("|")) for r in rows]
        assert len({len(b) for b in body}) == 1
        for name, cells in zip(tuning[::-1], body, strict=True):
            for at in range(0, len(cells), width // 4):
                if fret := cells[at : at + width // 4].strip("-"):
                    out.append((offset + at // (width // 4), parse_pitch(name) + int(fret)))
        offset += len(body[0]) // (width // 4)
    return sorted(out)


def test_tab_round_trip():
    info = grid_info()
    notes, truth = random_line(info, seed=4)
    text = bass_tab(quantize(notes, info), info)
    lead = 12  # tek vuruşluk eksik ölçü, dört vuruşa tamamlanır
    assert tab_notes(text, STANDARD) == [(s + lead, p) for s, _, p in truth]
    assert "D A D G" not in text


def test_tab_prefers_one_hand_position():
    info = grid_info()
    notes = [Note(k * 0.5, 0.4, p) for k, p in enumerate([33, 36, 38, 40, 41, 43, 45, 43, 41])]
    tab = bass_positions(notes)
    frets = [fret for _, fret in tab.positions if fret]
    assert max(frets) - min(frets) <= 5, tab.positions
    assert bass_tab([], info).startswith("Akort")


def test_low_notes_switch_tuning():
    low = [Note(0, 1, 28), Note(1, 1, 26)]
    assert bass_positions(low).tuning == ("D1", "A1", "D2", "G2")
    assert bass_positions([*low, Note(2, 1, 23)]).tuning == ("B0", "E1", "A1", "D2", "G2")
    with pytest.raises(ValueError, match="pes"):
        bass_positions([Note(0, 1, 20)])


# -- klasör ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stems(tmp_path_factory):
    """Mi minör, 100 vuruş/dk: bas, vokal, davul parçaları; piyano boş."""
    pytest.importorskip("librosa")
    folder = tmp_path_factory.mktemp("kanallar")
    harmonic, _drums, bass = song(4, "natural_minor", 100, repeats=2)
    size = len(harmonic)
    pattern = drum_pattern(100, bars=16, start=0.2)
    parts = drum_audio(pattern, size / RATE)
    voice = render(line([64, 67, 66, 64, 71, 69, 67, 66] * 7, 100, 1, start=0.2), FULL)
    voice = np.pad(voice, (0, size))[:size]
    audio = {
        "bass": bass, "guitar": harmonic - bass, "lead_vocals": voice, "vocals": voice,
        "piano": 0 * bass, "drums": sum(parts.values()), **parts,
    }  # fmt: skip
    for name, data in audio.items():
        sf.write(folder / f"Şarkı - 1 - {name}.wav", np.clip(data, -1, 1), RATE, subtype="PCM_24")
    (folder / "kapak - resim.png").write_bytes(b"x")
    return folder


def test_folder(stems, tmp_path):
    out = tmp_path / "nota"
    result = transcribe_folder(stems, out)["Şarkı - 1"]
    names = {p.name.removeprefix("Şarkı - 1 - ") for p in out.iterdir()}
    assert names == {
        "bas.mid", "bas.musicxml", "bas tab.txt", "vokal.mid", "vokal.musicxml", "davul.mid",
        "davul.musicxml", "gitar.mid", "gitar.musicxml", "gitar tab.txt", "notalar.mid",
        "akorlar.txt", "bilgi.txt",
    }  # fmt: skip
    assert result.info.key == "Mi minör"
    assert result.info.tempo == pytest.approx(100, rel=0.002)
    assert len(read_midi(out / "Şarkı - 1 - notalar.mid")[0]) == 6
    for part in ("bas", "vokal", "davul", "gitar"):
        assert read_musicxml(out / f"Şarkı - 1 - {part}.musicxml", result.info)[0]
    text = (out / "Şarkı - 1 - bilgi.txt").read_text(encoding="utf-8")
    assert "Mi minör" in text and "100.0 vuruş/dk" in text and "\nAkorlar  " in text
    chart = (out / "Şarkı - 1 - akorlar.txt").read_text(encoding="utf-8")
    assert result.chords and chart.startswith("Şarkı - 1 - akorlar\nTon: Mi minör")
    # İkinci çalıştırma var olan dosyaların üzerine yazmaz
    again = transcribe_folder(stems, out)["Şarkı - 1"]
    assert all(p.name.startswith("Şarkı - 1 (2) - ") for p in again.files)


def test_folder_with_missing_and_silent_stems(stems, tmp_path):
    folder = tmp_path / "az"
    folder.mkdir()
    for name in ("vocals", "drums"):
        (folder / f"a - {name}.wav").write_bytes((stems / f"Şarkı - 1 - {name}.wav").read_bytes())
    sf.write(folder / "a - bass.wav", np.zeros(RATE), RATE)
    result = transcribe_folder(folder, tmp_path / "c")["a"]
    assert set(result.notes) == {"vokal", "davul"}
    text = " ".join(result.warnings)
    assert "Bas kanalı boş" in text
    assert "--split-drums" in text
    assert "Ana vokal kanalı yok" in text


def test_folder_errors(tmp_path):
    with pytest.raises(ValueError, match="bulunamadı"):
        transcribe_folder(tmp_path / "yok", tmp_path / "c")
    with pytest.raises(ValueError, match="kanal dosyası yok"):
        transcribe_folder(tmp_path, tmp_path / "c")
    sf.write(tmp_path / "a - bass.wav", np.zeros(RATE), RATE)
    with pytest.raises(ValueError, match="boş"):
        transcribe_folder(tmp_path, tmp_path / "c")
