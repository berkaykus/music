"""Ayrılmış kanallardan nota: bas, ana vokal, davul, gitar, piyano; ton, tempo ve ölçü.

Sıra: ``analyze_song`` → ``transcribe_*`` (kayıttaki zamanlarıyla ``Note``) → ``quantize``
(vuruş ızgarası) → ``write_midi`` / ``write_musicxml`` / ``bass_tab``. ``transcribe_folder``
hepsini bir kanal klasörü için yapar. Gitar ve piyanoda sinir ağı kullanılır: ağırlıkları ilk
kullanımda indirilir, torch ister.
"""

from __future__ import annotations

from .chords import Chord, simplify, transcribe_chords
from .drums import transcribe_drum_mix, transcribe_drums
from .folder import Transcription, transcribe_folder, transcribe_stems
from .fretboard import guitar_tab
from .grid import (
    Tab,
    bass_positions,
    bass_tab,
    grid_error,
    legible,
    monophonic,
    quantize,
    swings,
    tab_text,
)
from .melodic import transcribe_bass, transcribe_melody
from .midi import write_midi
from .musicxml import write_musicxml
from .piano import split_hands
from .polyphonic import ModelUnavailable, transcribe_guitar, transcribe_piano
from .song import analyze_song
from .types import KeyGuess, Note, QuantizedNote, SongInfo

__all__ = [
    "Chord",
    "KeyGuess",
    "ModelUnavailable",
    "Note",
    "QuantizedNote",
    "SongInfo",
    "Tab",
    "Transcription",
    "analyze_song",
    "bass_positions",
    "bass_tab",
    "grid_error",
    "guitar_tab",
    "legible",
    "monophonic",
    "quantize",
    "simplify",
    "split_hands",
    "swings",
    "tab_text",
    "transcribe_bass",
    "transcribe_chords",
    "transcribe_drum_mix",
    "transcribe_drums",
    "transcribe_folder",
    "transcribe_guitar",
    "transcribe_melody",
    "transcribe_piano",
    "transcribe_stems",
    "write_midi",
    "write_musicxml",
]
