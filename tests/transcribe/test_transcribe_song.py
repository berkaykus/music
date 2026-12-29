"""Ton, tempo, ölçü ve akort: bilinen tonda ve hızda yapay parçalar."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from note_cases import RATE, drum_audio, drum_pattern, song

from stemlab.transcribe import SongInfo, analyze_song
from stemlab.transcribe.types import key_fifths, key_name, spell

pytest.importorskip("librosa")

# ton merkezi, dizi, tempo, akort (sent), ölçü
SONGS = [
    (0, "major", 100, 0, 4),
    (4, "major", 128, 30, 4),
    (3, "major", 84, 0, 4),
    (9, "minor", 120, 0, 4),
    (6, "minor", 140, -25, 4),
    (2, "natural_minor", 95, 0, 4),
    (4, "natural_minor", 122, 30, 4),
    (7, "relative_major", 110, 0, 4),
    (10, "relative_major", 160, 0, 4),
    (0, "major", 150, 0, 3),
    (1, "minor", 72, 0, 4),
]


@pytest.mark.parametrize(("tonic", "kind", "bpm", "cents", "meter"), SONGS)
def test_song(tonic, kind, bpm, cents, meter):
    harmonic, drums, bass = song(tonic, kind, bpm, cents, meter=meter)
    info = analyze_song(harmonic, RATE, drums=drums, bass=bass)
    assert (info.tonic, info.mode) == (tonic, "major" if "major" in kind else "minor")
    assert info.tuning_cents == pytest.approx(cents, abs=5)
    if info.tempo == pytest.approx(bpm, rel=0.02):
        assert info.tempo == pytest.approx(bpm, rel=0.002)  # uzun şarkıda ızgara kaymasın
        assert info.beats_per_bar == meter
        beat = 60 / bpm
        off = (info.beats[info.downbeat] - 0.2) / beat
        assert (off + 0.5) % meter - 0.5 == pytest.approx(0, abs=0.1)
    else:  # yarım/iki kat okuma kabul edilir ama doğru tempo da bildirilmelidir
        assert info.tempo_alternative == pytest.approx(bpm, rel=0.02)
    assert info.beats[0] <= 0.25 * 60 / info.tempo
    assert info.beats[-1] >= len(harmonic) / RATE


def test_full_mix_alone_is_enough():
    harmonic, drums, _ = song(9, "minor", 120)
    info = analyze_song(harmonic + drums, RATE)
    assert info.key == "La minör"
    assert info.tempo == pytest.approx(120, rel=0.002)
    assert info.steady


def test_tempo_change_is_followed():
    """110'dan 125'e hızlanan davul: vuruşlar her yerde kayda yakın kalır."""
    beat, times = 0.3, []
    while beat < 60:
        times.append(beat)
        beat += 60 / (110 + 15 * beat / 60)
    pattern = {name: [] for name in drum_pattern()}
    pattern |= {"kick": times[::2], "snare": times[1::2]}
    drums = sum(drum_audio(pattern, 61).values())
    info = analyze_song(song(0, "major", 100)[0], RATE, drums=drums)
    assert not info.steady
    beats = np.asarray(info.beats)
    error = [np.abs(beats - t).min() for t in times]
    assert np.median(error) < 0.03


def test_silence_is_an_error():
    with pytest.raises(ValueError, match="boş"):
        analyze_song(np.zeros(RATE, dtype=np.float32), RATE)


def test_missing_library_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "librosa", None)
    with pytest.raises(RuntimeError, match="stemlab'i"):
        analyze_song(np.ones(RATE, dtype=np.float32), RATE)


def test_key_names_and_spelling():
    assert key_name(3, "major") == "Mi bemol majör"
    assert key_name(6, "minor") == "Fa diyez minör"
    assert [key_fifths(t, "major") for t in (0, 7, 5, 6, 8)] == [0, 1, -1, 6, -4]
    names = {key_name(t, m) for t in range(12) for m in ("major", "minor")}
    assert len(names) == 24
    assert not any("çift" in name for name in names)
    assert spell(63, key_fifths(3, "major")) == ("E", -1, 4)
    assert spell(66, key_fifths(4, "minor")) == ("F", 1, 4)
    assert spell(61, key_fifths(2, "minor")) == ("C", 1, 4)  # Re minörün yeden sesi
    assert spell(60, 0) == ("C", 0, 4)
    assert spell(59, 0) == ("B", 0, 3)
    for tonic in range(12):
        for mode in ("major", "minor"):
            info = SongInfo(120, (0.0, 0.5), tonic=tonic, mode=mode)
            letters = {spell(60 + p, info.fifths)[0] for p in info.scale}
            assert len(letters) == 7, info.key  # dizinin her derecesi ayrı harf
            for pitch in range(20, 100):
                letter, alter, octave = spell(pitch, info.fifths)
                base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter]
                assert base + alter + 12 * (octave + 1) == pitch
                assert abs(alter) < 2 or abs(info.fifths) >= 5
