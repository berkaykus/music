"""Ayrılmış kanal klasöründen nota dosyaları: ``stemlab transcribe`` komutunun işi."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..types import MAIN_STEMS, SUBSTEM_PARENTS
from .drums import PIECES, transcribe_drum_mix, transcribe_drums
from .grid import bass_positions, bass_tab, grid_error, monophonic, quantize, swings
from .melodic import transcribe_bass, transcribe_melody
from .midi import write_midi
from .musicxml import write_musicxml
from .signal import is_silent
from .song import analyze_song
from .types import Note, SongInfo

SUFFIXES = (".wav", ".flac")
_KNOWN = (*MAIN_STEMS, *SUBSTEM_PARENTS)
_WEAK_DRUMS_DB = -15.0  # bundan zayıf davul çoğunlukla sızıntıdır; tempo ondan ölçülmez
_FAINT_DB = -30.0  # karışımın bu kadar altındaki kanal, ayırma artığı sayılır


@dataclass
class Transcription:
    info: SongInfo
    notes: dict[str, list[Note]]  # "bas" | "vokal" | "davul"
    warnings: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    summary: str = ""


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
    progress: Callable[[str], None] = lambda message: None,
) -> dict[str, Transcription]:
    """Klasördeki her şarkının notalarını ``out_dir`` içine yazar."""
    if not folder.is_dir():
        raise ValueError(f"Klasör bulunamadı: {folder}")
    songs = find_songs(folder)
    if not songs:
        raise ValueError(f"Klasörde '<şarkı> - <kanal>.wav/.flac' adlı kanal dosyası yok: {folder}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        song: _transcribe_song(song, stems, out_dir, grid, raw_timing, progress)
        for song, stems in songs.items()
    }


def transcribe_stems(
    song: str,
    stems: dict[str, Path],
    out_dir: Path,
    grid: int = 16,
    raw_timing: bool = False,
    progress: Callable[[str], None] = lambda message: None,
) -> Transcription:
    """``transcribe_folder``'ın tek şarkılık hâli: kanal dosyaları ``{kanal: yol}`` verilir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return _transcribe_song(song, stems, out_dir, grid, raw_timing, progress)


def _transcribe_song(
    song: str,
    stems: dict[str, Path],
    out_dir: Path,
    grid: int,
    raw_timing: bool,
    progress: Callable[[str], None],
) -> Transcription:
    loader = _Loader(stems)
    warnings: list[str] = []
    progress(f"{song}: ton, tempo ve ölçü bulunuyor")
    harmonic, drums = loader.total(drums=False), loader.total(drums=True)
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
    info = analyze_song(
        harmonic if tonal else drums,
        loader.rate,
        drums=drums if beating else None,
        bass=bass,
    )
    del harmonic, drums, present

    notes: dict[str, list[Note]] = {}
    if bass is not None:
        progress(f"{song}: bas")
        notes["bas"] = transcribe_bass(bass, loader.rate, info.tuning_cents)
    elif "bass" in stems:
        warnings.append("Bas kanalı boş ya da yalnız sızıntı; bas notası yazılmadı.")

    voice = next((name for name in ("lead_vocals", "vocals") if usable(name)), None)
    if voice:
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
        if used:
            progress(f"{song}: davul")
            notes["davul"] = []
            for name in used:  # bellekte tek kanal dursun
                notes["davul"] += transcribe_drums({name: loader.read(name)}, loader.rate)
            notes["davul"].sort(key=lambda n: (n.start, n.pitch))
    elif usable("drums"):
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
    notes = {name: found for name, found in notes.items() if found}
    if not notes:
        warnings.append("Nota çıkarılabilecek bas, vokal ya da davul kanalı bulunamadı.")
    result = Transcription(info, notes, warnings)
    _write(result, song, out_dir, grid, raw_timing)
    return result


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

    def total(self, drums: bool) -> np.ndarray | None:
        """Davulların ya da davul dışındaki kanalların toplamı; alt kanal, üstü yoksa sayılır."""
        out: np.ndarray | None = None
        for name in self.stems:
            family, covered = name, False
            while family in SUBSTEM_PARENTS:
                family = SUBSTEM_PARENTS[family]
                covered |= family in self.stems
            if covered or (family == "drums") != drums:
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


def _piece_plays(audio: np.ndarray, reference_db: float) -> bool:
    """Davul parçası çalıyor mu: vuruşlar seyrek olabildiği için tepe düzeyine bakılır."""
    peak = float(np.abs(audio).max(initial=0.0))
    return 20 * np.log10(peak + 1e-9) > reference_db - 12


# -- çıktı ----------------------------------------------------------------------------


def _write(result: Transcription, song: str, out_dir: Path, grid: int, raw_timing: bool) -> None:
    info, notes = result.info, result.notes
    written = {name: quantize(found, info, grid) for name, found in notes.items()}
    for name in ("bas", "vokal"):
        if name in written:
            written[name] = monophonic(written[name])
    names = [f"{name}{suffix}" for name in notes for suffix in (".mid", ".musicxml")]
    names += ["bas tab.txt"] if "bas" in notes else []
    names += ["notalar.mid"] if notes else []
    names += ["bilgi.txt"]
    base = _free_name(song, out_dir, names)

    def target(name: str) -> Path:
        path = out_dir / f"{base} - {name}"
        result.files.append(path)
        return path

    played: dict[str, Sequence] = notes if raw_timing else written
    for name, part in written.items():
        clef = {"bas": "bass", "vokal": "treble", "davul": "percussion"}[name]
        tab = bass_positions(part) if name == "bas" else None
        write_midi(target(f"{name}.mid"), {name: played[name]}, info)
        write_musicxml(
            target(f"{name}.musicxml"), name.capitalize(), part, info, clef, tab, title=song
        )
        if tab is not None:
            text = f"{song} - bas tabı\nTon: {info.key} · {info.tempo:.1f} vuruş/dk\n"
            target("bas tab.txt").write_text(text + bass_tab(part, info), encoding="utf-8")
    if notes:
        write_midi(target("notalar.mid"), played, info)
    result.warnings += _doubts(result, written, grid)
    result.summary = _summary(song, result, written)
    target("bilgi.txt").write_text(result.summary + "\n", encoding="utf-8")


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
    info, notes = result.info, result.notes
    out = []
    if info.key_confidence < 0.4 and info.alternatives:
        out.append(
            f"Ton kesin değil: {info.alternatives[0].name} de hemen hemen aynı ölçüde uyuyor."
        )
    minor, major = _third_balance(info, notes)
    against, other = (major, minor) if info.mode == "minor" else (minor, major)
    if against > 1.5 * other and against > 2:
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
    out.append(
        f"{info.beats_per_bar}/4 ölçü ve ölçü başının yeri "
        + (
            "bir tahmindir; belirgin bir düzen bulunamadı."
            if info.meter_is_guess
            else "akor değişimleri ile vuruş düzeninden çıkarıldı; yalnız 3/4 ile 4/4 denendi."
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
    if "davul" in notes:
        out.append(
            "Zil kanalındaki güçlü vuruşlar crash, zayıflar ride yazılır; bu bir tahmindir. Açık ve "
            "kapalı hi-hat ayrılmaz."
        )
    return out


def _summary(song: str, result: Transcription, written) -> str:
    info, notes = result.info, result.notes
    others = ", ".join(f"{k.name} ({k.score:.2f})" for k in info.alternatives[:3])
    start = max(0.0, info.beats[info.downbeat])
    lines = [
        song,
        f"Ton            : {info.key} (puan {info.key_score:.2f})",
        f"Diğer adaylar  : {others}",
        f"Tempo          : {info.tempo:.1f} vuruş/dk" + ("" if info.steady else " (ortalama)"),
        f"Ölçü           : {info.beats_per_bar}/4" + (" (tahmin)" if info.meter_is_guess else ""),
        f"İlk ölçü başı  : {start:.2f} sn",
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
            text += f" ({lost} kısa çarpma/kayma ızgarada yer almadı)" if lost else ""
            text += f", sürenin %{100 * inside / total:.0f}'i ton dizisinde"
        error = np.median(np.abs(grid_error(found, info)))
        lines.append(f"{name.capitalize():<15}: {text}, ızgaradan ortanca {1000 * error:.0f} ms")
    lines += [f"Not: {message}" for message in result.warnings]
    return "\n".join(lines)
