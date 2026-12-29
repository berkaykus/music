"""Nota çıkarma verileri: nota, ızgaraya oturtulmuş nota, şarkı bilgisi."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Major tonlarda bemolle yazılanlar; minör, ilgili majörün donanımını kullanır.
_MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 5: -1, 10: -2, 3: -3, 8: -4, 1: -5}
_MINOR_NAMED_FLAT = -6  # Mi bemol minör, Re diyez minör yerine

_LETTERS = "CDEFGAB"
_LETTER_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_TURKISH = {"C": "Do", "D": "Re", "E": "Mi", "F": "Fa", "G": "Sol", "A": "La", "B": "Si"}
_ACCIDENTAL = {-2: " çift bemol", -1: " bemol", 0: "", 1: " diyez", 2: " çift diyez"}


@dataclass(frozen=True)
class Note:
    """Kayıttaki bir nota. Davulda ``pitch`` General MIDI vurmalı çalgı numarasıdır."""

    start: float  # saniye
    duration: float  # saniye
    pitch: int  # MIDI numarası, La4 = 69
    velocity: int = 90  # 1..127
    confidence: float = 1.0  # 0..1

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True)
class QuantizedNote:
    """Vuruş ızgarasına oturtulmuş nota. ``step`` ilk vuruştan (``SongInfo.beats[0]``) sayılır."""

    step: int
    steps: int
    grid: int  # birlik notadaki adım sayısı: 16 = onaltılık
    note: Note  # kayıttaki özgün zamanlar

    @property
    def pitch(self) -> int:
        return self.note.pitch

    @property
    def velocity(self) -> int:
        return self.note.velocity


@dataclass(frozen=True)
class KeyGuess:
    tonic: int  # 0 = Do … 11 = Si
    mode: str  # "major" | "minor"
    score: float  # profil benzerliği + ilk/son ses payı, en çok 1,5 dolayı

    @property
    def name(self) -> str:
        return key_name(self.tonic, self.mode)


@dataclass(frozen=True)
class SongInfo:
    tempo: float  # dakikadaki vuruş (dörtlük)
    # Vuruş zamanları (saniye), kaydın tümünü örter. İlki kaydın başından önceye düşebilir.
    beats: tuple[float, ...]
    downbeat: int = 0  # ilk ölçü başının ``beats`` içindeki yeri
    beats_per_bar: int = 4
    meter_is_guess: bool = True
    steady: bool = True  # tempo kayıt boyunca sabit
    tempo_alternative: float | None = None  # yarım/iki kat okumalardan olası olanı
    tonic: int = 0
    mode: str = "major"
    key_confidence: float = 0.0  # 0..1, ikinci adaya göre fark
    alternatives: tuple[KeyGuess, ...] = ()  # diğer adaylar, iyiden kötüye
    key_score: float = 0.0
    tuning_cents: float = 0.0  # La=440'a göre akort kayması

    @property
    def key(self) -> str:
        return key_name(self.tonic, self.mode)

    @property
    def fifths(self) -> int:
        return key_fifths(self.tonic, self.mode)

    @property
    def reference_hz(self) -> float:
        """La4'ün kayıttaki frekansı."""
        return 440.0 * 2 ** (self.tuning_cents / 1200)

    @property
    def scale(self) -> frozenset[int]:
        """Tonun sesleri; minörde doğal dizi."""
        steps = (0, 2, 4, 5, 7, 9, 11) if self.mode == "major" else (0, 2, 3, 5, 7, 8, 10)
        return frozenset((self.tonic + s) % 12 for s in steps)

    @property
    def measure_starts(self) -> tuple[float, ...]:
        """MusicXML'deki ölçülerin kayıttaki başları (saniye), varsa eksik ilk ölçüyle birlikte."""
        first = [0] if self.downbeat else []
        bars = range(self.downbeat, len(self.beats), self.beats_per_bar)
        return tuple(self.beats[k] for k in (*first, *bars))

    def position(self, time: float | np.ndarray) -> np.ndarray:
        """Zamanı (saniye) ``beats[0]``'dan sayılan vuruş konumuna çevirir."""
        beats = np.asarray(self.beats)
        x = np.asarray(time, dtype=float)
        index = np.clip(np.searchsorted(beats, x, side="right") - 1, 0, len(beats) - 2)
        return index + (x - beats[index]) / (beats[index + 1] - beats[index])

    def time_at(self, position: float | np.ndarray) -> np.ndarray:
        """``position``'ın tersi."""
        beats = np.asarray(self.beats)
        x = np.asarray(position, dtype=float)
        index = np.clip(np.floor(x).astype(int), 0, len(beats) - 2)
        return beats[index] + (x - index) * (beats[index + 1] - beats[index])


def key_fifths(tonic: int, mode: str) -> int:
    """Donanım: + diyez, - bemol sayısı."""
    if mode == "major":
        return _MAJOR_FIFTHS[tonic % 12]
    fifths = _MAJOR_FIFTHS[(tonic + 3) % 12]
    return _MINOR_NAMED_FLAT if fifths == 6 else fifths


def key_name(tonic: int, mode: str) -> str:
    """Türkçe ton adı, ör. "Fa diyez minör"."""
    letter, alter, _ = spell(60 + tonic % 12, key_fifths(tonic, mode))
    return f"{_TURKISH[letter]}{_ACCIDENTAL[alter]} {'majör' if mode == 'major' else 'minör'}"


def spell(pitch: int, fifths: int) -> tuple[str, int, int]:
    """MIDI numarasını donanıma uygun yazar: ``(harf, değişim, oktav)``.

    Beşliler çemberinde ton merkezinin çevresindeki 12 ses kullanılır; dizi sesleri
    donanımdaki adlarını, dizi dışı sesler en yakın adı alır.
    """
    # Do = 0, Sol = 1 …; dizi fifths-1 .. fifths+5 arasındadır
    low = fifths - 3
    position = low + (pitch * 7 - low) % 12
    letter = "FCGDAEB"[(position + 1) % 7]
    alter = (position + 1) // 7
    octave = (pitch - alter - _LETTER_PITCH[letter]) // 12 - 1
    return letter, alter, octave


def pitch_name(pitch: int) -> str:
    """Kısa bilimsel ad, ör. "E1", "F#2"."""
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


def parse_pitch(name: str) -> int:
    """``pitch_name``'in tersi."""
    letter, rest = name[0].upper(), name[1:]
    alter = rest.count("#") - rest.count("b")
    return _LETTER_PITCH[letter] + alter + 12 * (int(rest.lstrip("#b")) + 1)
