"""Ayrılmış kanal klasöründen nota dosyaları: ``stemlab transcribe`` komutunun işi."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from ..types import MAIN_STEMS, SUBSTEM_PARENTS
from .chordchart import chord_chart, chord_notes, durations
from .chordchart import written as chords_written
from .chordnet import chord_posterior
from .chords import DETAILS, NAMINGS, Chord, transcribe_chords
from .drums import PIECES, transcribe_drum_mix, transcribe_drums
from .fretboard import DROP_D, STANDARD_GUITAR, guitar_tab
from .grid import (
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
from .signal import is_silent
from .song import AUTOMATIC, Overrides, hear_song
from .types import Note, QuantizedNote, SongInfo

SUFFIXES = (".wav", ".flac")
_KNOWN = (*MAIN_STEMS, *SUBSTEM_PARENTS)
_WEAK_DRUMS_DB = -15.0  # bundan zayıf davul çoğunlukla sızıntıdır; tempo ondan ölçülmez
# Altında kalan ortalama uyum: denenen riff ve makam kayıtları 0,67-0,71, akorlu pop 0,93
_LOOSE_FIT = 0.75
_FAINT_DB = -30.0  # karışımın bu kadar altındaki kanal, ayırma artığı sayılır
_QUIET_DB = -28.0  # RMS'i bunun altındaki gitar ya da piyanonun notaları az güvenilirdir
# Eşlik enerjisinin bundan çoğu piyano kanalındaysa akor modeli kullanılmaz: tek başına çalan
# piyanoda (IDMT kayıtları) 7'li akorları bozuyor. Piyanosu bu paydan çok olan 9 yapay grup
# kaydında (AAM) modelin katkısı zaten binde birkaçtı, yani vazgeçilen bir kazanç yok.
_PIANO_SHARE = 0.7
# Çok sesli kanallar: bölüm adı → kanal
POLYPHONIC = {"gitar": "guitar", "piyano": "piano"}


class Progress(Protocol):
    def __call__(self, message: str, fraction: float | None = None) -> None:
        """``fraction``: aşamanın biten bölümü (0..1); yalnız uzun aşamalarda bilinir."""


def _no_progress(message: str, fraction: float | None = None) -> None:
    pass


@dataclass(frozen=True)
class _Settings:
    grid: int = 16
    raw_timing: bool = False
    chord_names: str = "tr"
    chord_detail: str = "ayrıntılı"
    chord_model: bool = True
    guitar: bool = True
    piano: bool = True
    fewer_notes: bool = False
    threads: Callable[[], int] | None = None
    cancel: threading.Event | None = None
    overrides: Overrides = AUTOMATIC
    known: Mapping[str, list[Note]] = field(default_factory=dict)  # önceden çıkarılmış notalar


@dataclass
class Transcription:
    info: SongInfo
    notes: dict[str, list[Note]]  # "bas" | "vokal" | "davul" | "gitar" | "piyano"
    warnings: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    summary: str = ""
    chords: list[Chord] = field(default_factory=list)
    chord_method: str = ""  # akorların neyle bulunduğu; akor aranmadıysa boş
    overrides: Overrides = AUTOMATIC
    detected: SongInfo | None = None  # elle verilen değerler olmasaydı
    notices: list[str] = field(default_factory=list)  # uyarıların sesten gelen bölümü
    raw: dict[str, list[Note]] = field(default_factory=dict)  # boş çıkan bölümler de


def find_songs(folder: Path) -> dict[str, dict[str, Path]]:
    """Klasördeki ``<şarkı> - <kanal>.<uzantı>`` dosyaları: ``{şarkı: {kanal: yol}}``."""
    songs: dict[str, dict[str, Path]] = {}
    for path in sorted(folder.iterdir()):
        song, separator, stem = path.stem.rpartition(" - ")
        if path.suffix.lower() in SUFFIXES and separator and stem in _KNOWN:
            songs.setdefault(song, {}).setdefault(stem, path)
    return songs


def transcribe_folder(
    folder: Path,
    out_dir: Path,
    grid: int = 16,
    raw_timing: bool = False,
    chord_names: str = "tr",
    chord_detail: str = "ayrıntılı",
    progress: Progress = _no_progress,
    guitar: bool = True,
    piano: bool = True,
    fewer_notes: bool = False,
    chord_model: bool = True,
    overrides: Overrides = AUTOMATIC,
) -> dict[str, Transcription]:
    """Klasördeki her şarkının notalarını ``out_dir`` içine yazar.

    ``guitar`` ve ``piano`` kanal varsa çıkarılır; ağır çalışırlar ve ilk kullanımda model
    indirirler. ``fewer_notes`` bu ikisinde kuşkulu notaları eler. ``chord_model=False`` hazır
    akor ağını kullanmaz (o da ilk kullanımda iner; inemezse akorlar yine yazılır).
    ``overrides``: elle verilen tempo, ölçü ve ton; klasördeki bütün şarkılara uygulanır.
    """
    if chord_names not in NAMINGS or chord_detail not in DETAILS:
        raise ValueError(f"Bilinmeyen akor yazımı: {chord_names}, {chord_detail}")
    if not folder.is_dir():
        raise ValueError(f"Klasör bulunamadı: {folder}")
    songs = find_songs(folder)
    if not songs:
        raise ValueError(f"Klasörde '<şarkı> - <kanal>.wav/.flac' adlı kanal dosyası yok: {folder}")
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = _Settings(
        grid, raw_timing, chord_names, chord_detail, chord_model, guitar, piano, fewer_notes,
        overrides=overrides,
    )  # fmt: skip
    return {
        song: _transcribe_song(song, stems, out_dir, settings, progress)
        for song, stems in songs.items()
    }


def transcribe_stems(
    song: str,
    stems: dict[str, Path],
    out_dir: Path,
    progress: Progress = _no_progress,
    guitar: bool = True,
    piano: bool = True,
    threads: Callable[[], int] | None = None,
    cancel: threading.Event | None = None,
    overrides: Overrides = AUTOMATIC,
    known: Mapping[str, list[Note]] | None = None,
) -> Transcription:
    """``transcribe_folder``'ın tek şarkılık hâli: kanal dosyaları ``{kanal: yol}`` verilir.

    ``threads`` akor modelinden ve gitar ile piyanoda her pencereden önce sorulur: kullanılacak
    çekirdek sayısı. ``cancel`` gitar ve piyanoyu, bir de model indirmeyi hemen durdurur
    (``JobCancelled``). ``known``: aynı kanalların önceki sonucundaki ``Transcription.raw``;
    tempoya ve tona bağlı olmadıkları için bu bölümlerin notaları sesten yeniden çıkarılmaz.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = _Settings(
        guitar=guitar, piano=piano, threads=threads, cancel=cancel, overrides=overrides,
        known=known or {},
    )  # fmt: skip
    return _transcribe_song(song, stems, out_dir, settings, progress)


def rewrite(result: Transcription, song: str, out_dir: Path, chords: list[Chord]) -> Transcription:
    """Sonucu ``chords`` ile yeniden yazar; ses incelenmez, ``transcribe_stems`` ayarları geçer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    again = replace(result, chords=chords, warnings=list(result.notices), files=[])
    _write(again, song, out_dir, _Settings())
    return again


def _transcribe_song(
    song: str, stems: dict[str, Path], out_dir: Path, settings: _Settings, progress: Progress
) -> Transcription:
    loader = _Loader(stems)
    warnings: list[str] = []
    progress(f"{song}: ton, tempo ve ölçü bulunuyor")
    harmonic = loader.total(lambda family: family != "drums")
    drums = loader.total(lambda family: family == "drums")
    present = [part for part in (harmonic, drums) if part is not None]
    if not present or all(is_silent(part) for part in present):
        raise ValueError(f"Kanalların hepsi boş: {song}")
    reference = _loudness(sum(present))
    tonal = harmonic is not None and not is_silent(harmonic)
    if not tonal:
        warnings.append("Davul dışında ses yok: yazılan ton anlamsızdır.")

    def usable(name: str) -> bool:
        if name not in stems:
            return False
        audio = loader.read(name)
        return not is_silent(audio) and _loudness(audio) > reference + _FAINT_DB

    bass = loader.read("bass") if usable("bass") else None
    beating = drums is not None and _loudness(drums) > reference + _WEAK_DRUMS_DB
    heard = hear_song(
        harmonic if tonal else drums,
        loader.rate,
        drums=drums if beating else None,
        bass=bass,
    )
    detected = info = heard.info()
    if settings.overrides != AUTOMATIC:
        info = heard.info(settings.overrides)
    del harmonic, drums, present, heard

    notes: dict[str, list[Note]] = {}

    def ready(part: str) -> bool:
        if part in settings.known:
            notes[part] = list(settings.known[part])
        return part in settings.known

    if bass is not None:
        if not ready("bas"):
            progress(f"{song}: bas")
            notes["bas"] = transcribe_bass(bass, loader.rate, info.tuning_cents)
    elif "bass" in stems:
        warnings.append("Bas kanalı boş ya da yalnız sızıntı; bas notası yazılmadı.")

    # Vokal katılmaz: ezginin akor dışı sesleri akora eklenmiş gibi okunurdu. Bas, nota olarak
    # verilir; ses olarak ancak notası yoksa ya da tek çalgıysa katılır.
    apart = {"drums", "vocals"}
    harmony = loader.total(lambda family: family not in apart | {"bass"})
    if harmony is None or is_silent(harmony) or "bas" not in notes:
        harmony = loader.total(lambda family: family not in apart)
    chords: list[Chord] = []
    chord_method = ""
    if harmony is None or is_silent(harmony) or _loudness(harmony) <= reference + _FAINT_DB:
        warnings.append("Bas, gitar, piyano ya da diğer kanalında ses yok; akor yazılmadı.")
    else:
        progress(f"{song}: akorlar")
        posterior, chord_method = _chord_model(song, loader, harmony, settings, progress, warnings)
        chords = transcribe_chords(
            harmony, loader.rate, info, notes.get("bas"), settings.chord_detail, posterior
        )
    del harmony

    voice = next((name for name in ("lead_vocals", "vocals") if usable(name)), None)
    if voice:
        if not ready("vokal"):
            progress(f"{song}: vokal")
            notes["vokal"] = transcribe_melody(loader.read(voice), loader.rate, info.tuning_cents)
        if voice == "vocals":
            warnings.append(
                "Ana vokal kanalı yok; bütün vokal kullanıldı, geri vokaller notaya karışabilir."
            )
    elif "vocals" in stems or "lead_vocals" in stems:
        warnings.append("Vokal kanalı boş; vokal notası yazılmadı.")

    pieces = [name for name in PIECES if name in stems]
    if pieces:
        used = [name for name in pieces if _piece_plays(loader.read(name), reference)]
        if used and not ready("davul"):
            progress(f"{song}: davul")
            notes["davul"] = []
            for name in used:  # bellekte tek kanal dursun
                notes["davul"] += transcribe_drums({name: loader.read(name)}, loader.rate)
            notes["davul"].sort(key=lambda n: (n.start, n.pitch))
    elif usable("drums"):
        if not ready("davul"):
            progress(f"{song}: davul (parçalarına ayrılmamış)")
            notes["davul"] = transcribe_drum_mix(loader.read("drums"), loader.rate)
        warnings.append(
            "Davul parçalarına ayrılmamış; kick, trampet ve hi-hat yalnız frekans aralığından "
            "tahmin edildi. Daha doğru sonuç için ayırmayı --split-drums ile yapın."
        )
    if notes.get("davul") and not beating:
        warnings.append(
            "Davul kanalı çok zayıf; gerçek davul değil, diğer enstrümanların sızıntısı olabilir."
        )
    if "davul" not in notes and ("drums" in stems or pieces):
        warnings.append("Davul kanalları boş; davul notası yazılmadı.")
    for part, stem in POLYPHONIC.items():
        if not getattr(settings, stem) or not usable(stem):
            continue
        try:
            if not ready(part):
                notes[part] = _polyphonic(
                    part, song, loader.read(stem), loader.rate, info, settings, progress
                )
        except ModelUnavailable as exc:  # öbür kanalların notaları yitirilmesin
            warnings.append(f"{part.capitalize()} notası yazılmadı. {exc}")
            continue
        if settings.fewer_notes:
            warnings.append(f"{part.capitalize()}: yalnız belirgin notalar yazıldı (daha az nota).")
        if (level := _rms_db(loader.read(stem))) < _QUIET_DB:
            warnings.append(
                f"{part.capitalize()} kanalı çok kısık ({level:.0f} dBFS); notaları az güvenilirdir, "
                "bir bölümü diğer enstrümanların sızıntısı olabilir."
            )
    raw, notes = notes, {name: found for name, found in notes.items() if found}
    if not notes:
        warnings.append("Nota çıkarılabilecek kanal bulunamadı.")
    result = Transcription(
        info, notes, warnings, chords=chords, chord_method=chord_method,
        overrides=settings.overrides, detected=detected, notices=list(warnings), raw=raw,
    )  # fmt: skip
    _write(result, song, out_dir, settings)
    return result


def _chord_model(
    song: str,
    loader: _Loader,
    harmony: np.ndarray,
    settings: _Settings,
    progress: Progress,
    warnings: list[str],
) -> tuple[np.ndarray | None, str]:
    """Akor ağının sonucu (kullanılmıyorsa ``None``) ve özete yazılacak yöntem."""
    alone = "yalnız ses tayfı"
    if not settings.chord_model:
        return None, f"{alone} (akor modeli kapalı)"
    if "piano" in loader.stems:
        share = _energy(loader.read("piano")) / max(_energy(harmony), 1e-12)
        if share > _PIANO_SHARE:
            return None, f"{alone} (piyano ağırlıklı şarkıda akor modeli kullanılmaz)"
    # Ağ, bası da içeren kayıtlarla eğitilmiştir.
    whole = loader.total(lambda family: family not in {"drums", "vocals"})
    try:
        posterior = chord_posterior(
            whole, loader.rate, notify=_downloading(song, progress), cancel=settings.cancel,
            threads=settings.threads, progress=lambda: progress(f"{song}: akorlar"),
        )  # fmt: skip
    except ModelUnavailable as exc:
        warnings.append(f"Akorlar yalnız ses tayfından bulundu. {exc}")
        return None, alone
    return posterior, "ses tayfı ile hazır akor modeli birlikte"


def _downloading(song: str, progress: Progress) -> Callable[[str], None]:
    return lambda text: progress(f"{song}: {text[0].lower()}{text[1:]}")


def _polyphonic(
    part: str,
    song: str,
    audio: np.ndarray,
    rate: int,
    info: SongInfo,
    settings: _Settings,
    progress: Progress,
) -> list[Note]:
    message = f"{song}: {part}"
    progress(message)
    transcribe = transcribe_guitar if part == "gitar" else transcribe_piano
    return transcribe(
        audio, rate, info.tuning_cents, settings.fewer_notes, notify=_downloading(song, progress),
        progress=lambda fraction: progress(message, fraction), threads=settings.threads,
        cancel=settings.cancel,
    )  # fmt: skip


class _Loader:
    """Kanalları gerektikçe okur; tek kanala indirilmiş sesi verir."""

    def __init__(self, stems: dict[str, Path]) -> None:
        self.stems = stems
        self.rate = 0
        self._last: tuple[str, np.ndarray] | None = None

    def read(self, name: str) -> np.ndarray:
        import soundfile as sf

        if self._last is None or self._last[0] != name:
            data, rate = sf.read(str(self.stems[name]), dtype="float32", always_2d=True)
            if self.rate and rate != self.rate:
                raise ValueError(f"Kanalların örnekleme hızı farklı: {self.stems[name].name}")
            self.rate = rate
            self._last = (name, data.mean(axis=1))
        return self._last[1]

    def total(self, wanted: Callable[[str], bool]) -> np.ndarray | None:
        """Ana kanalı ``wanted`` olanların toplamı; alt kanal, üstü yoksa sayılır."""
        out: np.ndarray | None = None
        for name in self.stems:
            family, covered = name, False
            while family in SUBSTEM_PARENTS:
                family = SUBSTEM_PARENTS[family]
                covered |= family in self.stems
            if covered or not wanted(family):
                continue
            part = self.read(name)
            if out is None:
                out = part.copy()
            else:
                size = max(len(out), len(part))
                out = np.pad(out, (0, size - len(out)))
                out[: len(part)] += part
        return out


def _loudness(audio: np.ndarray) -> float:
    """En gürültülü bölümlerin düzeyi (dBFS): 0,1 saniyelik RMS'lerin 95. yüzdeliği."""
    size = 4410
    count = max(1, len(audio) // size)
    blocks = np.resize(audio, count * size).reshape(count, size)
    return float(np.percentile(10 * np.log10(np.square(blocks).mean(axis=1) + 1e-12), 95))


def _rms_db(audio: np.ndarray) -> float:
    return float(10 * np.log10(_energy(audio) + 1e-12))


def _energy(audio: np.ndarray) -> float:
    return float(np.square(audio, dtype=np.float64).mean())


def _piece_plays(audio: np.ndarray, reference_db: float) -> bool:
    """Davul parçası çalıyor mu: vuruşlar seyrek olabildiği için tepe düzeyine bakılır."""
    peak = float(np.abs(audio).max(initial=0.0))
    return 20 * np.log10(peak + 1e-9) > reference_db - 12


# -- çıktı ----------------------------------------------------------------------------


_CLEFS = {
    "bas": "bass", "vokal": "treble", "davul": "percussion", "gitar": "guitar", "piyano": "piano",
}  # fmt: skip


def _write(result: Transcription, song: str, out_dir: Path, settings: _Settings) -> None:
    info, notes, grid = result.info, result.notes, settings.grid
    symbols = chords_written(result.chords)
    written = {
        name: quantize(found, info, grid, chords=name in POLYPHONIC)
        for name, found in notes.items()
    }
    for name in ("bas", "vokal"):
        if name in written:
            written[name] = monophonic(written[name])
    names = [f"{name}{suffix}" for name in notes for suffix in (".mid", ".musicxml")]
    names += [f"{name} tab.txt" for name in ("bas", "gitar") if name in notes]
    names += ["notalar.mid"] if notes or symbols else []
    names += ["akorlar.txt"] if symbols else []
    names += ["bilgi.txt"]
    base = _free_name(song, out_dir, names)

    def target(name: str) -> Path:
        path = out_dir / f"{base} - {name}"
        result.files.append(path)
        return path

    played: dict[str, Sequence] = notes if settings.raw_timing else written
    head = f"Ton: {info.key} · {info.tempo:.1f} vuruş/dk\n"
    for name, part in written.items():
        tab, text, hands = None, "", []
        if name == "bas":
            tab, text = bass_positions(part), bass_tab(part, info)
        elif name == "gitar":
            part, tab = guitar_tab(part, info)
            text = tab_text(part, tab, info, STANDARD_GUITAR)
            result.warnings += _guitar_doubts(len(written[name]) - len(part), tab.tuning == DROP_D)
            part = legible(part)
        elif name == "piyano":
            part, hands = _staves(part)
        write_midi(target(f"{name}.mid"), {name: played[name]}, info)
        write_musicxml(
            target(f"{name}.musicxml"), name.capitalize(), part, info, _CLEFS[name], tab,
            title=song, chords=() if name == "davul" else symbols, hands=hands,
        )  # fmt: skip
        if text:
            title = f"{song} - {name} tabı\n"
            target(f"{name} tab.txt").write_text(title + head + text, encoding="utf-8")
    if notes or symbols:
        tracks = {**played, "akor": chord_notes(symbols)} if symbols else played
        marks = [(c.beat, c.name(info, settings.chord_names)) for c in symbols]
        write_midi(target("notalar.mid"), tracks, info, marks)
    if symbols:
        text = chord_chart(song, result.chords, info, settings.chord_names)
        target("akorlar.txt").write_text(text, encoding="utf-8")
    result.warnings += _doubts(result, written, grid)
    result.summary = _summary(song, result, written, settings.chord_names)
    target("bilgi.txt").write_text(result.summary + "\n", encoding="utf-8")


def _staves(part: list[QuantizedNote]) -> tuple[list[QuantizedNote], list[int]]:
    """Notalar ve elleri; her elin süreleri kendi portesinde okunur hâle getirilir."""
    hands = split_hands(part)
    pairs = [
        (note, hand)
        for hand in sorted(set(hands))
        for note in legible([n for n, h in zip(part, hands, strict=True) if h == hand])
    ]
    return [note for note, _ in pairs], [hand for _, hand in pairs]


def _free_name(song: str, out_dir: Path, names: list[str]) -> str:
    """Var olan dosyanın üzerine yazmayan ad öneki: "şarkı", "şarkı (2)", …"""
    base, number = song, 1
    while any((out_dir / f"{base} - {name}").exists() for name in names):
        number += 1
        base = f"{song} ({number})"
    return base


def _third_balance(info: SongInfo, notes: dict[str, list[Note]]) -> tuple[float, float]:
    """Bas ve vokalde küçük ve büyük üçlünün toplam süresi (saniye)."""
    line = [*notes.get("bas", ()), *notes.get("vokal", ())]
    minor, major = (
        sum(n.duration for n in line if (n.pitch - info.tonic) % 12 == step) for step in (3, 4)
    )
    return minor, major


def _doubts(result: Transcription, written, grid: int) -> list[str]:
    """Sonucun nerede tahmin olduğunu düz dille söyler."""
    info, notes, given = result.info, result.notes, result.overrides
    out = []
    if info.key_confidence < 0.4 and info.alternatives:
        out.append(
            f"Ton kesin değil: {info.alternatives[0].name} de hemen hemen aynı ölçüde uyuyor."
        )
    minor, major = _third_balance(info, notes)
    against, other = (major, minor) if info.mode == "minor" else (minor, major)
    if given.key is None and against > 1.5 * other and against > 2:
        out.append(
            "Bas ve vokal notalarındaki üçlü derece, bulunan majör/minör türüyle çelişiyor; "
            "aynı ses üzerindeki diğer tür de olası."
        )
    if info.tempo_alternative:
        out.append(
            f"Tempo {info.tempo:.1f} yerine {info.tempo_alternative:.1f} de sayılabilir "
            "(yarım ya da iki kat); nota değerleri buna göre değişir, sesin hızı değişmez."
        )
    if not info.steady:
        out.append(
            "Tempo sabit değil; vuruşlar kayıttan izlendi. Nota yazımında ortalama tempo yazılıdır."
        )
    meter = f"{info.beats_per_bar}/4 ölçü ve ölçü başının yeri "
    if given.beats_per_bar is not None:
        meter = f"{info.beats_per_bar}/4 ölçü elle verildi; ölçü başının yeri "
    if not given.bar_shift:
        out.append(
            meter
            + (
                "bir tahmindir; belirgin bir düzen bulunamadı."
                if info.meter_is_guess
                else "akor değişimleri ile vuruş düzeninden çıkarıldı"
                + ("." if given.beats_per_bar else "; yalnız 3/4 ile 4/4 denendi.")
            )
        )
    timed = notes.get("davul") or notes.get("bas") or []
    if swings(timed, info):
        out.append(
            "Vuruşlar üçlemeye (swing/12-8) onaltılıktan daha iyi uyuyor; nota yazımı ise düz "
            f"1/{grid} ızgarasındadır ve yaklaşık kalır."
        )
    if "bas" in written:
        tuning = bass_positions(written["bas"]).tuning
        if tuning[0] != "E1":
            low = [n for n in written["bas"] if n.pitch < 28]
            out.append(
                f"Mi telinden pes {len(low)} bas notası var; tab {' '.join(tuning)} akorduna "
                "göre yazıldı."
            )
    out += _chord_doubts(result.chords)
    if any(name in notes for name in POLYPHONIC):
        out.append(
            "Gitar ve piyanoda yoğun ya da bozulmuş (distortion) bölümlere çalınmamış notalar "
            "karışabilir. Nota yazımında üst üste süren sesler sonraki notada kesilir; tam süreler "
            "MIDI'dedir."
        )
    if "davul" in notes:
        out.append(
            "Zil kanalındaki güçlü vuruşlar crash, zayıflar ride yazılır; bu bir tahmindir. Açık ve "
            "kapalı hi-hat ayrılmaz."
        )
    return out


def _guitar_doubts(left_out: int, dropped: bool) -> list[str]:
    fingering = (
        "Gitar tabındaki tel ve perdeler çalınabilir bir öneridir; kayıtta nerede çalındığı "
        "sesten bilinemez."
    )
    out = [fingering]
    if dropped:
        out.append(
            "Gitarda Mi telinden pes notalar yineleniyor; tab 6. teli Re'ye indirilmiş akorda "
            f"({' '.join(DROP_D)}) göre yazıldı."
        )
    if left_out:
        out.append(
            f"{left_out} gitar notası tek gitarda aynı anda basılamadığı için nota ve tabda yer "
            "almadı (kanalda birden çok gitar ya da fazladan bulunmuş nota olabilir); MIDI'de vardır."
        )
    return out


def _chord_doubts(chords: list[Chord]) -> list[str]:
    sounding = [c for c in chords if c.root is not None]
    total = sum(c.end - c.start for c in chords)
    if total <= 0:
        return []
    voiced = sum(c.end - c.start for c in sounding)
    out = []
    fit = sum((c.end - c.start) * c.fit for c in sounding) / max(voiced, 1e-9)
    if voiced < 0.6 * total:
        out.append(
            f"Şarkının %{100 * (1 - voiced / total):.0f}'inde belirgin akor bulunamadı; bu yerler "
            '"N" ile gösterilir.'
        )
    if fit < _LOOSE_FIT:
        out.append(
            "Eşlik akor kalıplarına zayıf uyuyor (riff, bozulmuş gitar, tek sesli ya da makamsal "
            "ezgi olabilir); akorlar, özellikle ayrıntılı adları, güvenilir değildir."
        )
    doubtful = sum(c.end - c.start for c in chords if not c.sure) / total
    if doubtful > 0.02:
        out.append(
            f"Sürenin %{100 * doubtful:.0f}'inde akorun ayrıntısı (7'li, sus, 9'lu gibi) "
            'kuşkulu; çizelgede "?" ile işaretli, notada ve MIDI\'de sade adıyla yazıldı.'
        )
    return out


def _summary(song: str, result: Transcription, written, chord_names: str) -> str:
    info, notes = result.info, result.notes
    others = ", ".join(f"{k.name} ({k.score:.2f})" for k in info.alternatives[:3])
    start = max(0.0, info.beats[info.downbeat])
    given, found = result.overrides, result.detected or info

    def by_hand(value: object, before: str) -> str:
        return f" (elle verildi; bulunan: {before})" if value else ""

    guess = " (tahmin)" if info.meter_is_guess and not given.beats_per_bar else ""
    lines = [
        song,
        f"Ton            : {info.key} (puan {info.key_score:.2f})" + by_hand(given.key, found.key),
        f"Diğer adaylar  : {others}",
        f"Tempo          : {info.tempo:.1f} vuruş/dk"
        + ("" if info.steady else " (ortalama)")
        + by_hand(given.tempo, f"{found.tempo:.1f}"),
        f"Ölçü           : {info.beats_per_bar}/4{guess}"
        + by_hand(given.beats_per_bar, f"{found.beats_per_bar}/4"),
        f"İlk ölçü başı  : {start:.2f} sn"
        + (f" ({given.bar_shift:+d} vuruş elle kaydırıldı)" if given.bar_shift else ""),
        f"Akort          : La = {info.reference_hz:.1f} Hz ({info.tuning_cents:+.0f} sent)",
    ]
    for name, found in notes.items():
        text = f"{len(found)} nota"
        if name == "davul":
            text = f"{len(found)} vuruş"
        else:
            total = sum(n.duration for n in found)
            inside = sum(n.duration for n in found if n.pitch % 12 in info.scale)
            lost = len(found) - len(written[name])
            what = "aynı adımda yinelenen nota" if name in POLYPHONIC else "kısa çarpma/kayma"
            text += f" ({lost} {what} ızgarada yer almadı)" if lost else ""
            text += f", sürenin %{100 * inside / total:.0f}'i ton dizisinde"
        error = np.median(np.abs(grid_error(found, info)))
        lines.append(f"{name.capitalize():<15}: {text}, ızgaradan ortanca {1000 * error:.0f} ms")
    if result.chords:
        total = durations(result.chords, info, chord_names)
        text = ", ".join(f"{name} {seconds:.0f} sn" for name, seconds in total if seconds >= 0.5)
        lines.append(f"{'Akorlar':<15}: {text}")
        edited = sum(chord.edited for chord in result.chords)
        by = f"; {edited} akor elle düzeltildi" if edited else ""
        lines.append(f"{'Akor yöntemi':<15}: {result.chord_method}{by}")
    lines += [f"Not: {message}" for message in result.warnings]
    return "\n".join(lines)
