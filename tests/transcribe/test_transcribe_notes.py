"""Bas, vokal ve davul notaları: doğru yanıtı bilinen yapay sesle."""

from __future__ import annotations

import numpy as np
import pytest
from note_cases import FULL, bass_cases, drum_audio, drum_pattern, line, melody_cases
from note_synth import RATE, hz, render, scores, tone

from stemlab.transcribe import (
    transcribe_bass,
    transcribe_drum_mix,
    transcribe_drums,
    transcribe_melody,
)

BASS, MELODY = bass_cases(), melody_cases()


@pytest.mark.parametrize("name", BASS)
def test_bass(name):
    truth, harmonics, options = BASS[name]
    found = scores(transcribe_bass(render(truth, harmonics, **options), RATE), truth)
    assert found["f1"] >= 0.97, found
    assert abs(found["onset_ms"]) < 25
    assert found["offset_ok"] > 0.9


@pytest.mark.parametrize("name", MELODY)
def test_melody(name):
    audio, truth = MELODY[name]
    found = scores(transcribe_melody(audio, RATE), truth)
    assert found["f1"] >= 0.93, found
    assert abs(found["onset_ms"]) < 35


@pytest.mark.parametrize("bpm", [90, 120, 150])
def test_drums(bpm):
    pattern = drum_pattern(bpm)
    audio = drum_audio(pattern, 0.25 + 32 * 60 / bpm + 1)
    numbers = {"kick": 36, "snare": 38, "hihat": 42, "low_tom": 45, "mid_tom": 47, "cymbals": 49}
    truth = [(t, 0.1, numbers[name]) for name, times in pattern.items() for t in times]
    found = scores(transcribe_drums(audio, RATE), truth)
    assert found["f1"] >= 0.97, found
    assert abs(found["onset_ms"]) < 5
    # Parçalara ayrılmamış davulda yalnız kick için sıkı ölçüt aranır.
    mix = [n for n in transcribe_drum_mix(sum(audio.values()), RATE) if n.pitch == 36]
    kicks = [t for t in truth if t[2] == 36]
    assert scores(mix, kicks)["recall"] >= 0.95


def test_residue_between_notes_is_dropped():
    """Susturulan telin zayıf, pes tınısı nota sayılmaz; kısa ama güçlü nota kalır."""
    truth = line([38, 43, 45, 43] * 4, 74, 2, 0.5)
    audio = render(truth, FULL)
    for start, seconds, _ in truth[::2]:
        part = 0.02 * tone(hz(25), 0.15, FULL)
        at = int((start + seconds + 0.02) * RATE)
        audio[at : at + len(part)] += part.astype(np.float32)
    found = scores(transcribe_bass(audio, RATE), truth)
    assert found["f1"] == 1, found


def test_dyad_is_not_read_an_octave_low():
    """Si1 + Fa diyez2 birlikte çalınınca ortak kök Si0'dır; çalınan ses Si1'dir."""
    truth = line([35] * 8, 100, 2)
    audio = render(truth, FULL) + render([(s, d, 42) for s, d, _ in truth], FULL)
    assert {n.pitch for n in transcribe_bass(audio, RATE)} == {35}


def test_stereo_and_silence():
    truth = line([33, 40, 38, 36], 100)
    audio = render(truth, FULL)
    stereo = np.stack([audio, audio], axis=1)
    assert transcribe_bass(stereo, RATE) == transcribe_bass(audio, RATE)
    empty = np.zeros((RATE, 2), dtype=np.float32)
    assert transcribe_bass(empty, RATE) == transcribe_melody(empty, RATE) == []
    assert transcribe_bass(np.zeros(0, dtype=np.float32), RATE) == []
    assert transcribe_drums({"kick": empty}, RATE) == transcribe_drum_mix(empty, RATE) == []
    with pytest.raises(ValueError, match="Bilinmeyen davul"):
        transcribe_drums({"zurna": audio}, RATE)


def test_drum_hit_cut_off_at_the_end():
    """Kayıt vuruş sürerken kesilse de çökme olmaz."""
    rate = 44100
    for extra in (0.005, 0.03, 0.04):
        t = np.arange(int((4 + extra) * rate)) / rate
        phase = t % 0.5
        kick = (0.7 * np.exp(-phase * 25) * np.sin(2 * np.pi * 55 * phase)).astype(np.float32)
        notes = transcribe_drums({"kick": kick}, rate)
        assert len(notes) >= 7
        assert all(note.start < len(kick) / rate for note in notes)
