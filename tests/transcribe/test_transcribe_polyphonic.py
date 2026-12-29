"""Gitar ve piyano: ağ çıkışının çözülmesi, pencereler, tab, iki porte, modelsiz durumlar."""

from __future__ import annotations

import json
import struct
import threading
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np
import pytest
import requests
import soundfile as sf
from note_cases import FULL, RATE
from note_synth import render, scores

from stemlab.models import CHORD_MODEL, NOTE_MODELS
from stemlab.transcribe import (
    Note,
    SongInfo,
    guitar_tab,
    legible,
    polyphonic,
    quantize,
    split_hands,
    tab_text,
    transcribe_folder,
    transcribe_guitar,
    transcribe_piano,
    write_musicxml,
)
from stemlab.transcribe.fretboard import DROP_D, FRETS, SPAN, STANDARD_GUITAR, finger
from stemlab.transcribe.piano import LEFT, RIGHT
from stemlab.transcribe.types import parse_pitch
from stemlab.types import JobCancelled

PURE = (1.0, 0.12)  # yer tutucu tayf tepelerini nota sayar; güçlü harmonik onu yanıltır
INFO = SongInfo(120.0, tuple(0.5 * k for k in range(80)), tonic=9, mode="minor")
SHAPES = [(45, 52, 57, 60, 64), (43, 47, 50, 55, 59, 67), (48, 52, 55, 60, 64), (40, 47, 52)]


def strummed(bars: int = 12):
    """Bir saniyede bir akor; ``(başlangıç, süre, perde)``."""
    return [(0.5 + k, 0.9, p) for k in range(bars) for p in SHAPES[k % len(SHAPES)]]


def bump(curve, at, peak=0.9):
    """Ağın çizdiği gibi iki yana doğrusal inen tepe; ``at`` kesirli olabilir."""
    for k in range(int(at) - 5, int(at) + 7):
        curve[k] = max(curve[k], peak * (1 - abs(k - at) / 6))


# -- çıkıştan notaya ------------------------------------------------------------------------


def test_decode():
    onset, offset, frame, velocity = (np.zeros((400, 88), dtype=np.float32) for _ in range(4))
    key = 60 - 21
    bump(onset[:, key], 50.3)
    bump(offset[:, key], 118.0)  # sürme eğrisinden önce biten nota
    bump(onset[:, key], 200)  # aynı perde sürerken yeniden vurulur
    bump(onset[:, key], 260, 0.45)
    frame[50:122, key] = frame[200:300, key] = 0.9
    velocity[:, key] = 0.5
    bump(onset[:, 0], 100, 0.2)  # eşiğin altında
    notes = polyphonic.decode((onset, offset, frame, velocity), 0.4)
    assert [n.pitch for n in notes] == [60, 60, 60]
    assert [n.start for n in notes] == pytest.approx([0.503, 2.0, 2.6], abs=0.002)
    assert [n.end for n in notes] == pytest.approx([1.18, 2.59, 3.0], abs=0.002)
    assert notes[0].velocity == 64 and notes[2].confidence == pytest.approx(0.45)
    assert len(polyphonic.decode((onset, offset, frame, velocity), 0.5)) == 2


def test_windows_cover_the_recording_once():
    """Pencere sınırlarında (7,9, 15,9 ve 23,9. sn) nota yitmez ve yinelenmez."""
    truth = [(0.1 + 0.4 * k, 0.35, 57 + 5 * k % 24) for k in range(74)]
    seen = []
    found = transcribe_piano(render(truth, PURE), RATE, progress=seen.append)
    assert [n.pitch for n in found] == [pitch for *_, pitch in truth]
    assert [n.start for n in found] == pytest.approx([start for start, *_ in truth], abs=0.03)
    assert seen == sorted(seen) and (seen[0], seen[-1]) == (0, 1) and len(seen) == 5


def test_note_at_the_very_start():
    found = transcribe_guitar(render([(0.0, 0.8, 57)], PURE), RATE)
    assert [n.pitch for n in found][:1] == [57] and found[0].start < 0.05


def test_out_of_tune_recording():
    truth = strummed()
    found = transcribe_piano(render(truth, PURE, cents=45), RATE, tuning_cents=45)
    result = scores(found, truth)
    assert result["precision"] > 0.95 and abs(result["onset_ms"]) < 15


def test_cancel_between_windows():
    cancel = threading.Event()

    def progress(fraction):
        if fraction > 0:
            cancel.set()

    with pytest.raises(JobCancelled):
        transcribe_guitar(render(strummed(30), FULL), RATE, progress=progress, cancel=cancel)


def test_guitar_range():
    def low(times):
        return [Note(t, 0.3, 38) for t in times]

    notes = [Note(k * 0.5, 0.4, 45) for k in range(60)] + [Note(3, 1, 30), Note(4, 1, 90)]
    kept = polyphonic._playable_range([*notes, *low([5.0])])
    assert {n.pitch for n in kept} == {45}  # tek pes ses sızıntı sayılır
    kept = polyphonic._playable_range([*notes, *low([1, 9, 17, 25])])
    assert {n.pitch for n in kept} == {38, 45}


def test_silence():
    empty = np.zeros((RATE, 2), dtype=np.float32)
    assert transcribe_guitar(empty, RATE) == transcribe_piano(empty, RATE) == []


# -- ızgara -------------------------------------------------------------------------------


def test_strummed_chord_lands_on_one_step():
    notes = [Note(1.03 + 0.012 * k, 0.4, p) for k, p in enumerate(SHAPES[0])]
    assert len({n.step for n in quantize(notes, INFO)}) == 2
    assert {n.step for n in quantize(notes, INFO, chords=True)} == {8}


def test_legible():
    notes = quantize(
        [Note(0, 0.7, 45), Note(0, 0.2, 57), Note(1.0, 0.1, 60), Note(3.0, 0.15, 62)], INFO
    )
    assert [(n.step, n.steps) for n in legible(notes)] == [(0, 8), (0, 8), (8, 2), (24, 2)]


# -- gitar ----------------------------------------------------------------------------------


def frets(pitches, tuning=STANDARD_GUITAR):
    """Akor kitaplarındaki yazım: pes telden tize perdeler."""
    row = finger([(0.0, pitches, [1.0] * len(pitches))], tuning)[0]
    by_string = {place[0]: place[1] for place in row if place}
    return " ".join(str(by_string.get(6 - k, "x")) for k in range(6))


def test_common_chord_shapes():
    assert frets((40, 47, 52, 56, 59, 64)) == "0 2 2 1 0 0"  # Mi majör
    assert frets((41, 48, 53, 57, 60, 65)) == "1 3 3 2 1 1"  # Fa majör, bare
    assert frets((40, 47, 52)) == "0 2 2 x x x"  # güç akoru
    assert frets((38, 45, 50), DROP_D) == "0 0 0 x x x"


@pytest.mark.parametrize("seed", range(4))
def test_every_position_is_playable(seed):
    rng = np.random.default_rng(seed)
    low = 38 if seed % 2 else 40
    chords = []
    for k in range(80):
        size = int(rng.integers(1, 9))
        pitches = sorted(rng.choice(np.arange(low, 87), size, replace=False).tolist())
        chords.append((0.2 * k, pitches, rng.random(size).tolist()))
    tuning = DROP_D if seed % 2 else STANDARD_GUITAR
    for (_, pitches, weights), row in zip(chords, finger(chords, tuning), strict=True):
        placed = [place for place in row if place]
        assert placed and len({string for string, _ in placed}) == len(placed)
        pressed = [fret for _, fret in placed if fret]
        assert not pressed or max(pressed) - min(pressed) <= SPAN
        assert all(0 <= fret <= FRETS for _, fret in placed)
        for pitch, place in zip(pitches, row, strict=True):
            assert place is None or parse_pitch(tuning[6 - place[0]]) + place[1] == pitch
        if None in row:  # çıkarılan nota varsa en ağırı değildir
            assert row[int(np.argmax(weights))] is not None or len(placed) < 6


def test_guitar_files(tmp_path):
    truth = [(k * 0.5, 0.45, p) for k in range(16) for p in SHAPES[k % 4]]
    notes = quantize([Note(*note) for note in truth], INFO, chords=True)
    played, tab = guitar_tab(notes, INFO)
    assert len(played) == len(truth) and tab.tuning == STANDARD_GUITAR
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Gitar", legible(played), INFO, clef="guitar", tab=tab)
    root = ET.parse(path).getroot()
    found = [staff_notes(root, None)[k][:2] for k in range(len(truth))]
    assert found == [(Fraction(k), p) for k in range(16) for p in SHAPES[k % 4]]
    assert root.findtext(".//clef/sign") == "G" and len(root.findall(".//staff-tuning")) == 6
    text = tab_text(played, tab, INFO, STANDARD_GUITAR)
    rows = [row.split("|")[1] for row in text.splitlines() if row[2:3] == "|"][:6]
    opens = [parse_pitch(name) for name in reversed(tab.tuning)]
    column = {o + int(row[0]) for o, row in zip(opens, rows, strict=True) if row[0] != "-"}
    assert column == set(SHAPES[0])


def test_low_notes_switch_the_guitar_to_drop_d():
    notes = quantize([Note(0, 1, 38), Note(1, 1, 45)], INFO)
    tab = guitar_tab(notes, INFO)[1]
    assert tab.tuning == DROP_D and tab.positions[0] == (6, 0)


# -- piyano ----------------------------------------------------------------------------------


def staff_notes(root, staff):
    """Portenin ``(vuruş, perde, süre)`` notaları; her ölçü ve porte tam dolu olmalı."""
    divisions = int(root.findtext(".//divisions"))
    octave = int(root.findtext(".//transpose/octave-change") or 0)
    out, held, begin = [], {}, 0
    for measure in root.iterfind("part/measure"):
        now = last = total = 0
        for element in measure:
            if element.tag == "backup":
                assert now == 4 * divisions
                now -= int(element.findtext("duration"))
            if element.tag != "note":
                continue
            size, chord = int(element.findtext("duration")), element.find("chord") is not None
            last = last if chord else now
            now += 0 if chord else size
            if staff is not None and element.findtext("staff") != str(staff):
                continue
            total += 0 if chord else size
            if (pitch := element.find("pitch")) is None:
                continue
            base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
            number = base[pitch.findtext("step")] + int(pitch.findtext("alter") or 0)
            number += 12 * (int(pitch.findtext("octave")) + 1 + octave)
            ties = {t.get("type") for t in element.iterfind("tie")}
            at, before = held.pop(number) if "stop" in ties else (begin + last, 0)
            if "start" in ties:
                held[number] = (at, before + size)
            else:
                out.append((Fraction(at, divisions), number, Fraction(before + size, divisions)))
        assert total == 4 * divisions
        begin += total
    assert not held
    return sorted(out)


def test_hands():
    melody = [Note(k * 0.5, 0.4, p) for k, p in enumerate([72, 74, 76, 72, 67, 64, 60, 62])]
    bass = [Note(k * 0.5, 0.4, p) for k, p in enumerate([48, 43, 45, 41, 48, 43, 45, 41])]
    notes = quantize([*melody, *bass], INFO)
    assert split_hands(notes) == [RIGHT if n.note in melody else LEFT for n in notes]
    wide = quantize([Note(0, 1, p) for p in (43, 50, 55, 64, 67, 72)], INFO)
    assert split_hands(wide) == [LEFT] * 3 + [RIGHT] * 3
    assert split_hands([]) == []


def test_piano_has_two_full_staves(tmp_path):
    right = [(0.0, 1.9, 72), (0.0, 1.9, 76), (2.0, 2.4, 79), (8.0, 0.4, 72)]
    left = [(0.0, 0.5, 48), (0.5, 0.5, 52), (1.0, 3.0, 55)]
    notes = quantize([Note(*n) for n in right + left], INFO)
    hands = [RIGHT if n.pitch > 60 else LEFT for n in notes]
    path = tmp_path / "a.musicxml"
    write_musicxml(path, "Piyano", notes, INFO, clef="piano", hands=hands)
    root = ET.parse(path).getroot()
    assert root.findtext(".//staves") == "2"
    assert [c.findtext("sign") for c in root.iter("clef")] == ["G", "F"]
    upper, lower = staff_notes(root, RIGHT), staff_notes(root, LEFT)
    assert [n[:2] for n in upper] == [(0, 72), (0, 76), (4, 79), (16, 72)]
    assert lower == [(0, 48, 1), (1, 52, 1), (2, 55, 6)]
    with pytest.raises(ValueError, match="eli"):
        write_musicxml(path, "Piyano", notes, INFO, clef="piano")


# -- klasör ve model ---------------------------------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    pytest.importorskip("librosa")
    path = tmp_path / "kanallar"
    path.mkdir()
    audio = render(strummed(), FULL)
    bass = render([(s, d, p - 12) for s, d, p in strummed() if p < 49], FULL)
    size = max(len(audio), len(bass))
    for name, data in {"guitar": audio, "piano": 0.06 * audio, "bass": bass}.items():
        sf.write(path / f"a - {name}.wav", np.pad(data, (0, size - len(data))), RATE, "FLOAT")
    return path


def test_folder_with_guitar_and_piano(folder, tmp_path):
    result = transcribe_folder(folder, tmp_path / "b")["a"]
    assert set(result.notes) == {"bas", "gitar", "piyano"}
    warnings = " ".join(result.warnings)
    assert "Piyano kanalı çok kısık" in warnings and "çalınabilir bir öneridir" in warnings
    assert "Gitar          : " in result.summary and "Piyano         : " in result.summary
    root = ET.parse(tmp_path / "b" / "a - piyano.musicxml").getroot()
    assert staff_notes(root, RIGHT) and staff_notes(root, LEFT)
    skipped = transcribe_folder(folder, tmp_path / "c", guitar=False, piano=False)["a"]
    assert set(skipped.notes) == {"bas"}
    fewer = transcribe_folder(folder, tmp_path / "d", fewer_notes=True)["a"]
    assert any("daha az nota" in w for w in fewer.warnings)


def test_missing_model_leaves_the_other_parts(folder, tmp_path, monkeypatch):
    pytest.importorskip("torch")

    def offline(*args, **options):
        raise requests.ConnectionError("yok")

    monkeypatch.setenv("STEMLAB_BACKEND", "audio-separator")
    monkeypatch.setenv("STEMLAB_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(requests, "get", offline)
    result = transcribe_folder(folder, tmp_path / "b")["a"]
    assert set(result.notes) == {"bas"}
    text = " ".join(result.warnings)
    assert "Gitar notası yazılmadı. Gitar nota modeli indirilemedi" in text
    assert "internet bağlantısı" in text and "Piyano notası yazılmadı" in text
    # Akorlar model olmadan da yazılır
    assert "Akorlar yalnız ses tayfından bulundu. Akor modeli indirilemedi" in text
    assert result.chords and result.chord_method == "yalnız ses tayfı"
    assert (tmp_path / "b" / "a - akorlar.txt").is_file()


def test_when_the_chord_model_is_used(folder, tmp_path, monkeypatch):
    def run(name, songs=folder, **options):
        found = transcribe_folder(songs, tmp_path / name, guitar=False, piano=False, **options)["a"]
        method = next(r for r in found.summary.splitlines() if r.startswith("Akor yöntemi"))
        info = (tmp_path / name / "a - bilgi.txt").read_text(encoding="utf-8")
        assert found.chords and method in info
        return method.partition(": ")[2]

    assert run("b") == "ses tayfı ile hazır akor modeli birlikte"

    def unwanted(*args, **options):
        raise AssertionError("akor modeli çalıştırıldı")

    monkeypatch.setattr("stemlab.transcribe.folder.chord_posterior", unwanted)
    assert run("c", chord_model=False) == "yalnız ses tayfı (akor modeli kapalı)"
    # Aynı eşlik piyano kanalındayken
    alone = tmp_path / "piyano"
    alone.mkdir()
    (alone / "a - piano.wav").write_bytes((folder / "a - guitar.wav").read_bytes())
    (alone / "a - bass.wav").write_bytes((folder / "a - bass.wav").read_bytes())
    assert "piyano ağırlıklı" in run("d", alone)


def test_missing_torch(folder, monkeypatch):
    monkeypatch.setenv("STEMLAB_BACKEND", "audio-separator")
    monkeypatch.setattr(polyphonic.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(polyphonic.ModelUnavailable, match="torch"):
        transcribe_guitar(render(strummed(2), FULL), RATE)


def test_model_addresses():
    for file in (*NOTE_MODELS.values(), CHORD_MODEL):
        assert file.url.startswith("https://") and file.url.endswith(file.name)
        assert "/resolve/main/" not in file.url  # sürümü sabit
        assert len(file.sha256) == 64 and file.size > 9e6


def test_safetensors_reader(tmp_path):
    pytest.importorskip("torch")
    from stemlab.transcribe import crnn

    half = np.array([[1.5, -2.0]], dtype=np.float16).tobytes()
    header = json.dumps(
        {
            "__metadata__": {"a": "b"},
            "x": {"dtype": "F16", "shape": [1, 2], "data_offsets": [0, 4]},
            "n": {"dtype": "I64", "shape": [], "data_offsets": [4, 12]},
        }
    ).encode()
    path = tmp_path / "a.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + half + struct.pack("<q", 7))
    found = crnn._safetensors(path)
    assert found["x"].tolist() == [[1.5, -2.0]] and str(found["x"].dtype) == "torch.float32"
    assert found["n"].item() == 7
    with pytest.raises(RuntimeError, match="uymuyor"):
        crnn.load_network(path)


def test_network_shape_and_thread_count():
    torch = pytest.importorskip("torch")
    from stemlab.transcribe.crnn import NoteNetwork

    network = NoteNetwork().eval()
    flat = [m.eps for m in network.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert set(flat) == {0.01} and network.frame_model.bn5.eps == 1e-5
    with torch.inference_mode():
        out = network(torch.zeros(1, 16000))
    assert [tuple(part.shape) for part in out] == [(1, 101, 88)] * 4


def test_other_threads_keep_their_core_count(monkeypatch):
    """Ayırma aynı anda başlarsa bütün çekirdekleri kullanabilmelidir."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("STEMLAB_BACKEND", "audio-separator")
    before = torch.get_num_threads()
    wanted, seen = before + 1, []
    with polyphonic._limited_threads(wanted):
        inside = torch.get_num_threads()
        polyphonic._elsewhere(lambda: seen.append(torch.get_num_threads()))
    assert (inside, seen, torch.get_num_threads()) == (wanted, [before], before)


@pytest.mark.slow
@pytest.mark.parametrize("transcribe", [transcribe_guitar, transcribe_piano])
def test_real_model(transcribe):
    """Model iner ve yapay akorları okur."""
    pytest.importorskip("torch")
    truth = strummed()
    found = scores(transcribe(render(truth, FULL, noise=1e-4), RATE), truth)
    assert found["f1"] > 0.8, found
