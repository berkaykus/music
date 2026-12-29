"""Ayrılmış kanallardan nota: bas, ana vokal, davul; şarkının tonu, temposu ve ölçüsü.

Sıra: ``analyze_song`` → ``transcribe_*`` (kayıttaki zamanlarıyla ``Note``) → ``quantize``
(vuruş ızgarası) → ``write_midi`` / ``write_musicxml`` / ``bass_tab``. ``transcribe_folder``
hepsini bir kanal klasörü için yapar.
"""

from __future__ import annotations

from .chords import Chord, simplify, transcribe_chords
from .drums import transcribe_drum_mix, transcribe_drums
from .folder import Transcription, transcribe_folder, transcribe_stems
from .grid import (
    BassTab,
    bass_positions,
    bass_tab,
    grid_error,
    monophonic,
    quantize,
    swings,
)
from .melodic import transcribe_bass, transcribe_melody
from .midi import write_midi
from .musicxml import write_musicxml
from .song import analyze_song
from .types import KeyGuess, Note, QuantizedNote, SongInfo

__all__ = [
    "BassTab",
    "Chord",
    "KeyGuess",
    "Note",
    "QuantizedNote",
    "SongInfo",
    "Transcription",
    "analyze_song",
    "bass_positions",
    "bass_tab",
    "grid_error",
    "monophonic",
    "quantize",
    "simplify",
    "swings",
    "transcribe_bass",
    "transcribe_chords",
    "transcribe_drum_mix",
    "transcribe_drums",
    "transcribe_folder",
    "transcribe_melody",
    "transcribe_stems",
    "write_midi",
    "write_musicxml",
]
