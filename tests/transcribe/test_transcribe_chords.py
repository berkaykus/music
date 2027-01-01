"""Akor bulma: bilinen yapay eşliklerde süreyle tartılmış doğruluk, adlar, çizelge."""

from __future__ import annotations

import itertools
import threading
from dataclasses import replace

import numpy as np
import pytest
from chord_cases import RATE, accompaniment, grid, late_changes, recall, sequence

from stemlab.transcribe import (
    Chord,
    KeyGuess,
    Note,
    SongInfo,
    Transcription,
    chordnet,
    saved,
    transcribe_chords,
)
from stemlab.transcribe.chordchart import bars_of, chord_chart, chord_notes, frequent_progression
from stemlab.transcribe.chordnet import FRAME_SECONDS, SIZE, VOCABULARY, chord_posterior
from stemlab.transcribe.chords import QUALITIES, ChordEdit, edit_chords, keep_edits
from stemlab.transcribe.polyphonic import ModelUnavailable
from stemlab.transcribe.song import Overrides
from stemlab.types import JobCancelled

librosa = pytest.importorskip("librosa")

POP = [
    (0, "maj"),
    (9, "min"),
    (5, "maj"),
    (7, "maj"),
    (0, "maj"),
    (5, "maj"),
    (2, "min"),
    (7, "maj"),
]
ROOTS = (0, 5, 9, 2)


def found_in(truth, bpm, tonic=0, mode="major", detail="ayrıntılı", **options):
    audio, notes = accompaniment(truth, bpm, **options)
    info = grid(truth, bpm, options.get("cents", 0.0), tonic, mode)
    return transcribe_chords(audio, RATE, info, notes, detail), info


@pytest.mark.parametrize(
    ("bpm", "options"),
    [
        (100, {"style": "tutulan"}),
        (70, {"style": "vurulan", "voicing": "çevrim"}),
        (160, {"style": "vurulan", "voicing": "yayık"}),
        (120, {"style": "arpej"}),
        (120, {"style": "arpej", "voicing": "yayık", "bass": False}),
        (100, {"cents": 30.0}),
        (100, {"cents": -30.0, "style": "tutulan", "bass": False}),
        (100, {"melody": 0.05}),
        (140, {"melody": 0.05, "bass": False}),
    ],
)
def test_triads(bpm, options):
    truth = sequence(POP)
    found, _ = found_in(truth, bpm, **options)
    score = recall(found, truth, bpm)
    assert score["root"] >= 0.97 and score["majmin"] >= 0.97, (score, found)
    assert score["exact"] >= 0.95, (score, found)  # sade akora ayrıntı eklenmez
    assert late_changes(found, truth, bpm) == (0, 0, len(truth) - 1)


@pytest.mark.parametrize("quality", [q for q in QUALITIES if q not in ("maj", "min")])
@pytest.mark.parametrize("style", ["vurulan", "arpej"])
def test_every_quality_with_bass(quality, style):
    """Renk sesi zayıf duyulursa ad sadeleşebilir (Sol9 → Soladd9); fazladan ses eklenmez."""
    truth = sequence([(root, quality) for root in ROOTS])
    found, _ = found_in(truth, 100, style=style)
    score = recall(found, truth, 100)
    assert score["root"] >= 0.95, (score, found)
    for item in found:
        wanted = truth[min(len(truth) - 1, (item.beat + item.beats // 2) // 4)]
        steps = {(tone - wanted.root) % 12 for tone in item.tones}
        assert steps <= {step % 12 for step in QUALITIES[quality].steps}, (item, wanted)
    # Dört-beş sesli akorlarda dörtte bir sadeleşme görülür; arpejli 9 ve m9 ise çoğunlukla.
    rich = quality in ("7", "m7", "maj9")
    if not (style == "arpej" and quality in ("9", "m9")):
        assert score["exact"] >= (0.75 if rich else 0.95), (score, found)


def test_changes_on_half_bars_and_single_beats():
    items = [(0, "maj", 2), (7, "maj", 2), (9, "min", 2), (5, "maj", 2)] * 3
    truth = sequence(items)
    found, _ = found_in(truth, 90)
    assert recall(found, truth, 90)["majmin"] >= 0.95
    assert late_changes(found, truth, 90) == (0, 0, len(truth) - 1)
    # Bir vuruşta çözülen askılar
    truth = sequence([(9, "sus4", 1), (9, "maj", 3), (2, "sus2", 1), (2, "maj", 3)] * 2)
    found, _ = found_in(truth, 90, tonic=9)
    assert recall(found, truth, 90)["exact"] >= 0.95, found
    assert [c.quality for c in found] == ["sus4", "maj", "sus2", "maj"] * 2


def test_distorted_power_chords_have_no_third():
    truth = sequence([(4, "5"), (9, "5"), (7, "5"), (2, "5")])
    for drive in (4.0, 12.0):
        found, _ = found_in(truth, 120, 4, "minor", drive=drive)
        assert recall(found, truth, 120)["exact"] >= 0.95, found
        triads = sequence([(4, "min"), (0, "maj"), (7, "maj"), (2, "maj")])
        found, _ = found_in(triads, 120, 4, "minor", drive=drive)
        assert recall(found, triads, 120)["majmin"] >= 0.95, found


def test_bass_settles_root_and_inversion():
    """Lam7 ile Do6 aynı seslerdir; adı bas belirler. Akor içi başka bas, çevrim olarak yazılır."""
    truth = sequence([(9, "m7"), (0, "6"), (2, "min", 4, 5), (0, "maj", 4, 4)])
    found, info = found_in(truth, 100, 2, "minor")
    assert [c.name(info) for c in found[:4]] == ["Lam7", "Do6", "Rem/Fa", "Do/Mi"]


def test_silence_and_single_notes_are_not_chords():
    truth = sequence([(0, "maj"), (0, "maj"), (7, "maj")])
    audio, _ = accompaniment(truth, 120, bass=False)
    audio[2 * RATE : 4 * RATE] = 0
    found = transcribe_chords(audio, RATE, grid(truth, 120))
    assert [c.root for c in found if 2.1 < (c.start + c.end) / 2 < 3.9] == [None]
    assert found[-1].root in (7, None) and found[0].root == 0
    assert all(a.end == pytest.approx(b.start) for a, b in itertools.pairwise(found))
    empty = transcribe_chords(np.zeros(4 * RATE, dtype=np.float32), RATE, grid(truth, 120))
    assert [c.root for c in empty] == [None]


def test_simple_detail_merges_to_triads():
    truth = sequence([(9, "7"), (9, "maj"), (2, "m7"), (2, "min")])
    found, info = found_in(truth, 100, 2, "minor", detail="basit")
    assert [c.name(info) for c in found[:2]] == ["La", "Rem"]
    assert all(c.sure for c in found)
    with pytest.raises(ValueError, match="ayrıntı"):
        found_in(truth, 100, detail="orta")


# -- hazır akor modeliyle birleştirme ------------------------------------------------------


def opinion(truth, bpm, sure=8.0) -> np.ndarray:
    """Ağın yerine: ``(başlangıç, uzunluk, kök, ağın bildiği tür ya da None)`` için log olasılık."""
    end = max(t.beat + t.beats for t in truth) + 2
    out = np.full((int(end * 60 / bpm / FRAME_SECONDS), SIZE), -sure)
    names = [row[0] for row in VOCABULARY]
    for item in truth:
        a, b = (round(at * 60 / bpm / FRAME_SECONDS) for at in (item.beat, item.beat + item.beats))
        # Sade adın çevrimsiz satırı listenin sonundadır
        row = len(names) - 1 - names[::-1].index(item.quality) if item.quality != "N" else None
        out[a:b, 0 if row is None else 1 + 12 * row + item.root] = 0
    return out - np.log(np.exp(out).sum(axis=1, keepdims=True))


def fused(truth, heard, bpm=100, tonic=0, mode="major", **options):
    audio, notes = accompaniment(truth, bpm, **options)
    info = grid(truth, bpm, 0.0, tonic, mode)
    plain = transcribe_chords(audio, RATE, info, notes)
    return plain, transcribe_chords(audio, RATE, info, notes, posterior=opinion(heard, bpm)), info


def test_model_table_is_consistent():
    heads = chordnet._HEADS
    assert heads.shape == (SIZE, 6) == (301, 6)
    assert {row[0] for row in VOCABULARY} <= set(QUALITIES)
    # Si bemol minör 7 / bas La bemol değil, kök: üçlü 13 + 10, bas 1 + 10, 7'li sınıfı 2
    at = 1 + 12 * [row[0] for row in VOCABULARY].index("m7") + 10
    assert heads[at].tolist() == [23, 11, 2, 0, 0, 0]
    assert (heads[1:, :2] >= 1).all() and heads[:, 0].max() < 73 and heads[:, 1].max() == 12


def test_posterior_from_the_stand_in():
    truth = sequence(POP)
    audio, _ = accompaniment(truth, 100)
    calls = []
    found = chord_posterior(audio, RATE, progress=lambda: calls.append(1))
    assert found.shape == (int(len(audio) / RATE / FRAME_SECONDS) + 1, SIZE) and calls == [1]
    assert np.exp(found).sum(axis=1) == pytest.approx(1)
    middle = [round((t.beat + 2) * 0.6 / FRAME_SECONDS) for t in truth]
    assert [(k - 1) % 12 for k in found[middle].argmax(axis=1)] == [t.root for t in truth]


def test_long_recordings_are_read_in_equal_parts(monkeypatch):
    truth = sequence(POP)
    audio, _ = accompaniment(truth, 100)
    whole, calls = chord_posterior(audio, RATE), []
    monkeypatch.setattr(chordnet, "_WINDOW", len(whole) // 3 + 1)
    monkeypatch.setattr(chordnet, "_MARGIN", 20)
    parts = chord_posterior(audio, RATE, progress=lambda: calls.append(1))
    assert len(calls) == 3 and np.allclose(parts, whole)


def test_model_does_not_spoil_clear_triads():
    """Ağla kroma aynı şeyi diyorsa sonuç bozulmaz; açıkça duyulanı yanlış öneri değiştiremez."""
    truth = sequence(POP)
    _, found, _ = fused(truth, truth)
    assert recall(found, truth, 100)["exact"] >= 0.95
    assert late_changes(found, truth, 100) == (0, 0, len(truth) - 1)
    wrong = sequence([((root + 1) % 12, quality) for root, quality in POP])
    _, found, _ = fused(truth, wrong)
    assert recall(found, truth, 100)["root"] >= 0.95, found


@pytest.mark.parametrize("quality", ["sus2", "sus4", "7sus4", "add9", "6"])
def test_model_does_not_erase_colours(quality):
    """Ağ bu akorların yerine düz majör dese de kromadan okunan ad kalır."""
    truth = sequence([(root, quality) for root in ROOTS])
    heard = sequence([(root, "maj") for root in ROOTS])
    plain, found, _ = fused(truth, heard)
    before, after = recall(plain, truth, 100)["exact"], recall(found, truth, 100)["exact"]
    assert before >= 0.95 and after >= before, found
    # Sade adda ağın üçlüsü yazılır; ton dışıysa (Do majörde Re ve La) tondaki üçlü.
    sus = "sus" in quality
    assert all(c.base == ("min" if sus and c.root in (2, 9) else "maj") for c in found if c.sure)


def test_suspended_dominant_in_minor_stays_major():
    truth = sequence([(2, "min"), (9, "sus4"), (9, "maj"), (2, "min")])
    heard = sequence([(2, "min"), (9, "maj"), (9, "maj"), (2, "min")])
    _, found, info = fused(truth, heard, 100, 2, "minor")
    assert [c.name(info) for c in found[:4]] == ["Rem", "Lasus4", "La", "Rem"]
    assert found[1].simple().name(info) == "La"


def test_power_chords_do_not_become_major():
    """Ağ 5'li akora majör der; ton dışı ve duyulmayan üçlü ne ayrıntılı ne sade ada yazılır."""
    truth = sequence([(4, "5"), (9, "5"), (2, "5"), (4, "5")])
    heard = sequence([(root, "maj") for root in (4, 9, 2, 4)])
    _, found, info = fused(truth, heard, 120, 4, "minor", drive=6.0)
    assert recall(found, truth, 120)["exact"] >= 0.95, found
    assert [c.simple().name(info) for c in found[:3]] == ["Mi5", "La5", "Re"]  # Fa# tondadır
    assert all(c.sure for c in found if c.quality == "5")


def test_model_cannot_silence_a_playing_part():
    truth = sequence(POP)
    plain, found, _ = fused(truth, [truth[0].__class__(0, 32, 0, "N")])
    assert [(c.root, c.quality) for c in found] == [(c.root, c.quality) for c in plain]


def test_missing_chord_model(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    audio, _ = accompaniment(sequence([(0, "maj")]), 100)
    monkeypatch.setenv("STEMLAB_BACKEND", "audio-separator")
    monkeypatch.setenv("STEMLAB_MODELS", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(chordnet.importlib.util, "find_spec", lambda name: None)
        with pytest.raises(ModelUnavailable, match="onnxruntime"):
            chord_posterior(audio, RATE)

    def offline(*args, **options):
        raise requests.ConnectionError("yok")

    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(requests, "get", offline)
    with pytest.raises(ModelUnavailable, match="internet"):
        chord_posterior(audio, RATE)
    monkeypatch.setattr(chordnet, "fetch", lambda *args: tmp_path / "bozuk.onnx")
    (tmp_path / "bozuk.onnx").write_bytes(b"bozuk")
    with pytest.raises(ModelUnavailable, match="silip"):
        chord_posterior(audio, RATE)


def test_broken_network_and_cancel(monkeypatch):
    audio, _ = accompaniment(sequence([(0, "maj")]), 100)

    def broken(spectrum):
        raise MemoryError

    monkeypatch.setattr(chordnet, "_load", lambda *args: broken)
    with pytest.raises(ModelUnavailable, match="MemoryError"):
        chord_posterior(audio, RATE)
    stop = threading.Event()
    stop.set()
    with pytest.raises(JobCancelled):
        chord_posterior(audio, RATE, cancel=stop)


@pytest.mark.slow
def test_real_chord_model():
    pytest.importorskip("onnxruntime")
    truth = sequence(POP)
    audio, notes = accompaniment(truth, 100)
    posterior = chord_posterior(audio, RATE)
    found = transcribe_chords(audio, RATE, grid(truth, 100), notes, posterior=posterior)
    assert recall(found, truth, 100)["exact"] >= 0.95, found
    middle = [round((t.beat + 2) * 0.6 / FRAME_SECONDS) for t in truth]
    heard = [(k - 1) % 12 for k in posterior[middle].argmax(axis=1)]
    assert sum(a == t.root for a, t in zip(heard, truth, strict=True)) >= 7, heard


# -- adlar ve yazım ------------------------------------------------------------------------


def info_in(tonic, mode, **options) -> SongInfo:
    beats = tuple(0.5 * k for k in range(41))
    return SongInfo(120, beats, tonic=tonic, mode=mode, meter_is_guess=False, **options)


def chord(root, quality="maj", bass=None, beat=0, beats=4, sure=1.0) -> Chord:
    base = QUALITIES[quality].base or "maj"
    return Chord(
        beat / 2, (beat + beats) / 2, root, base, quality, bass, 0.9, sure, 0.9, beat, beats
    )


def test_names_and_degrees():
    minor, sharp, major = info_in(2, "minor"), info_in(4, "minor"), info_in(9, "major")
    rows = [
        (minor, chord(2, "min"), "Rem", "Dm", "i"),
        (minor, chord(10, "maj"), "Sib", "Bb", "VI"),
        (minor, chord(9, "7"), "La7", "A7", "V7*"),
        (minor, chord(9, "sus4"), "Lasus4", "Asus4", "Vsus4"),
        (minor, chord(2, "min", 5), "Rem/Fa", "Dm/F", "i"),
        (minor, chord(3, "maj7"), "Mibmaj7", "Ebmaj7", "♭IImaj7*"),
        (minor, chord(4, "m7b5"), "Mim7b5", "Em7b5", "iiø7"),
        (minor, chord(0, "5"), "Do5", "C5", "VII5"),
        (sharp, chord(6, "m7"), "Fa#m7", "F#m7", "ii7*"),
        (sharp, chord(3, "dim"), "Re#dim", "D#dim", "♯vii°*"),
        (major, chord(5, "maj"), "Fa", "F", "♭VI*"),
        (major, chord(4, "maj", 8), "Mi/Sol#", "E/G#", "V"),
        (major, chord(5, "min", 8), "Fam/Lab", "Fm/Ab", "♭vi*"),
        (sharp, chord(7, "add9"), "Soladd9", "Gadd9", "IIIadd9"),
    ]
    for info, item, turkish, letters, degree in rows:
        assert (item.name(info), item.name(info, "en"), item.degree(info)) == (
            turkish, letters, degree,
        )  # fmt: skip
    none = Chord(0, 1, None)
    assert (none.name(minor), none.degree(minor), none.tones) == ("N", "N", ())
    with pytest.raises(ValueError, match="Akor adları"):
        chord(0).name(minor, "de")


def test_chart_and_progression():
    info = info_in(2, "minor", downbeat=1)
    row = [
        (2, "min", 4),
        (10, "maj", 2),
        (5, "maj", 2),
        (0, "maj", 4),
        (9, "sus4", 1),
        (9, "maj", 3),
    ]
    chords, at = [chord(9, beat=0, beats=1)], 1
    for _ in range(2):
        for root, quality, beats in row:
            chords.append(chord(root, quality, None, at, beats, 0.2 if quality == "sus4" else 1.0))
            at += beats
    bars = bars_of(chords, info)
    assert [len(b) for b in bars] == [1] + [4] * 8
    text = chord_chart("şarkı", chords, info)
    assert "Ton: Re minör · 120.0 vuruş/dk · 4/4 ölçü\n" in text
    assert "| Rem | Sib Fa | Do | La | (x2)" in text
    line = next(r for r in text.splitlines() if r.lstrip().startswith("1 "))
    cells = [" ".join(c.split()) for c in line.split("|")[1:-1]]
    assert cells == ["Rem . . .", "Sib . Fa .", "Do . . .", "Lasus4? La . ."]
    assert "0:00.5" in line and '"?"' in text
    assert "Dm . . ." in chord_chart("şarkı", chords, info, "en")
    bars, times = frequent_progression(chords, info)
    assert (len(bars), times) == (4, 2)
    assert frequent_progression(chords[:3], info) is None


def test_chord_notes_spell_the_chord():
    notes = chord_notes([chord(9, "7", 1, beat=4, beats=2), Chord(3, 4, None, beat=6, beats=2)])
    assert [n.pitch for n in notes] == [57, 61, 64, 67, 37]
    assert {(n.step, n.steps) for n in notes} == {(16, 8)}
    assert all(isinstance(n.note, Note) for n in notes)


# -- elle düzeltme ------------------------------------------------------------------------


def hand_info(**options) -> SongInfo:
    return SongInfo(120.0, tuple(k / 2 for k in range(17)), **options)


def spans(chords) -> list[tuple]:
    return [(c.beat, c.beats, c.root, c.quality, c.edited) for c in chords]


def test_edited_chords_replace_only_what_changed():
    info = hand_info(tonic=9, mode="minor", downbeat=1)
    first = Chord(0, 2, 9, "min", "m7", 7, 0.8, 0.3, 0.9, 0, 4)
    found = [first, Chord(2, 7.9, None, beat=4, beats=12, measure=1, beat_in_measure=3)]
    same = edit_chords(found, [ChordEdit(4, 9, "m7", 7), ChordEdit(12, None)], info)
    assert same == found
    edits = [ChordEdit(4, 9, "m7", 7), ChordEdit(2, 2, "sus4", 2), ChordEdit(10, 2, "sus4")]
    chords = edit_chords(found, edits, info)
    assert chords[0] == first and not chords[0].sure
    assert spans(chords)[1:] == [(4, 2, 2, "sus4", True), (6, 10, 2, "sus4", True)]
    assert [c.base for c in chords[1:]] == ["min", "min"]  # La minörde Re: üçlüsü Fa
    assert chords[1].sure and chords[1].bass is None  # kökle aynı bas yazılmaz
    assert (chords[2].start, chords[2].end, chords[2].measure) == (3.0, 7.9, 2)
    for wrong in (
        [ChordEdit(16, 3, "maj13")],
        [ChordEdit(15, None)],
        [ChordEdit(16, 0, "maj", 12)],
    ):
        with pytest.raises(ValueError):
            edit_chords(found, wrong, info)


def test_edits_stay_in_place_in_a_new_result():
    info = hand_info()
    old = [Chord(0, 2, 0, "maj", "maj", beat=0, beats=4),
           Chord(2, 4, 5, "maj", "maj", beat=4, beats=4, edited=True),
           Chord(4, 8, 7, "maj", "maj", beat=8, beats=8)]  # fmt: skip
    new = [
        Chord(0, 3, 9, "min", "min", beat=0, beats=6),
        Chord(3, 8, 2, "min", "min", beat=6, beats=10),
    ]
    kept = keep_edits(new, old, info)
    assert spans(kept) == [(0, 4, 9, "min", False), (4, 4, 5, "maj", True), (8, 8, 2, "min", False)]
    assert [(c.start, c.end) for c in kept] == [(0, 2), (2, 4), (4, 8)]


def test_saved_result_reads_back(tmp_path):
    guess = KeyGuess(0, "major", 0.5)
    info = hand_info(tonic=4, alternatives=(guess,), tuning_cents=3.5)
    notes = {"bas": [Note(0.1, 0.2, 40, 80, 0.7)], "gitar": []}
    chord = Chord(0, 8, 4, "maj", "7", 8, 0.5, 0.6, 0.7, 0, 16, edited=True)
    result = Transcription(
        info, {"bas": notes["bas"]}, chords=[chord], chord_method="x", notices=["uyarı"],
        overrides=Overrides("half", 3, 1, (4, "major")), detected=hand_info(),
    )  # fmt: skip
    path = tmp_path / "kaynak.json"
    saved.save(path, saved.Saved(result, [replace(chord, edited=False)], "şarkı"), notes)
    back = saved.load(path)
    assert back.result == replace(result, raw=notes)
    assert (back.song, back.found) == ("şarkı", [replace(chord, edited=False)])
    for broken in ("{", "[]", '{"format": 1}', '{"format": 99}'):
        path.write_text(broken, "utf-8")
        with pytest.raises(ValueError):
            saved.load(path)
