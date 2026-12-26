"""Ses okuma, yeniden örnekleme, yazma ve ölçüm yardımcıları.

Her şey float32'dir ve parça parça işlenir; uzun dosyalar belleğe tümüyle alınmaz.
Zaman ekseni bu modülde her zaman ilk eksendir: (örnek, kanal).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from . import paths
from .scratch import map_file
from .types import AudioInfo

BLOCK = 1 << 18  # örnek; 44,1 kHz'de yaklaşık 6 sn
SILENCE_DB = -120.0
# 32 bit boyut alanı olan WAV/AIFF sınırı; üstbilgi payı bırakılır.
RIFF_LIMIT = 4 * 1024**3 - 1024 * 1024


class AudioDecodeError(ValueError):
    """Dosya geçerli bir ses dosyası değil ya da çözülemiyor."""


def to_db(value: float) -> float:
    return max(20 * math.log10(value), SILENCE_DB) if value > 0 else SILENCE_DB


# -- okuma ----------------------------------------------------------------------


def _int(value: object) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return 0


def probe(path: Path) -> AudioInfo:
    """ffprobe ile dosya bilgisi. Ses akışı yoksa ``AudioDecodeError`` fırlatır.

    ``FileNotFoundError`` yalnızca ffprobe kurulu değilse oluşur.
    """
    command = [
        paths.ffprobe_exe(), "-v", "error", "-select_streams", "a:0", "-show_streams", "-show_format",
        "-of", "json", "-i", ffmpeg_path(path),
    ]  # fmt: skip
    run = subprocess.run(command, capture_output=True, check=False, **paths.subprocess_kwargs())
    try:
        data = json.loads(run.stdout or b"{}")
    except json.JSONDecodeError:
        data = {}
    streams = data.get("streams") or []
    # Rastgele veriyi ffprobe bazen 1 puanla "mp3" sanır; gerçek dosyalar 25 ve üstü alır.
    score = _int(data.get("format", {}).get("probe_score"))
    if run.returncode != 0 or not streams or score <= 5:
        raise AudioDecodeError(f"Ses dosyası okunamadı: {Path(path).name}")
    stream, container = streams[0], data.get("format", {})
    sample_rate, channels = _int(stream.get("sample_rate")), _int(stream.get("channels"))
    if sample_rate <= 0 or channels <= 0:
        raise AudioDecodeError(f"Ses akışı geçersiz: {Path(path).name}")

    codec = str(stream.get("codec_name", "unknown"))
    bit_depth: int | None = None
    if codec.startswith("pcm_") or codec in ("flac", "alac", "wavpack", "ape", "tta"):
        bit_depth = _int(stream.get("bits_per_raw_sample")) or _int(stream.get("bits_per_sample"))
    tags: dict[str, str] = {}
    for source in (stream.get("tags"), container.get("tags")):
        tags.update({str(k).lower(): str(v) for k, v in (source or {}).items()})
    duration = 0.0
    for value in (stream.get("duration"), container.get("duration")):
        try:
            duration = float(value)
            break
        except (TypeError, ValueError):
            continue
    return AudioInfo(
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
        bit_depth=bit_depth or None,
        title=tags.get("title") or None,
        artist=tags.get("artist") or None,
    )


def ffmpeg_path(path: Path) -> str:
    """ffmpeg/ffprobe'a verilecek yol.

    Linux ve macOS'ta "file:" öneki, içinde ':' geçen adların protokol sanılmasını önler.
    Windows'ta dosya adında ':' olamaz ve ffmpeg "C:\\..." yolunu olduğu gibi tanır.
    """
    if os.name == "nt":
        return str(Path(path).absolute())
    return f"file:{Path(path).absolute()}"


def decode(path: Path, info: AudioInfo, workdir: Path) -> np.ndarray:
    """Dosyayı (n, kanal) float32 memmap olarak çözer. 2'den çok kanal stereoya indirilir."""
    channels = min(info.channels, 2)
    raw = workdir / "source.f32"
    command = [
        paths.ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", ffmpeg_path(path), "-map", "0:a:0",
        "-ac", str(channels), "-ar", str(info.sample_rate), "-c:a", "pcm_f32le", "-f", "f32le",
        ffmpeg_path(raw),
    ]  # fmt: skip
    run = subprocess.run(command, capture_output=True, check=False, **paths.subprocess_kwargs())
    frames = raw.stat().st_size // (4 * channels) if raw.exists() else 0
    if frames == 0:
        detail = run.stderr.decode("utf-8", "replace").strip().splitlines()
        reason = f" ({detail[-1]})" if detail else ""
        raise AudioDecodeError(f"Ses dosyası çözülemedi: {Path(path).name}{reason}")
    audio = map_file(raw, (frames, channels), np.float32, "r+")
    for start in range(0, frames, BLOCK):
        block = audio[start : start + BLOCK]
        if not np.isfinite(block).all():
            audio[start : start + BLOCK] = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
    return audio


def blocks(audio: np.ndarray, size: int = BLOCK) -> Iterator[np.ndarray]:
    for start in range(0, audio.shape[0], size):
        yield np.asarray(audio[start : start + size], dtype=np.float32)


def read_blocks(path: Path, size: int = BLOCK) -> Iterator[np.ndarray]:
    with sf.SoundFile(str(path)) as handle:
        while True:
            block = handle.read(size, dtype="float32", always_2d=True)
            if not len(block):
                return
            yield block


# -- yeniden örnekleme -------------------------------------------------------------


def resampled_length(length: int, rate_in: int, rate_out: int) -> int:
    return length if rate_in == rate_out else max(round(length * rate_out / rate_in), 1)


def resample(
    source: Iterable[np.ndarray], rate_in: int, rate_out: int, channels: int, length: int
) -> Iterator[np.ndarray]:
    """soxr VHQ ile akış hâlinde yeniden örnekler; toplam tam olarak ``length`` örnek verir.

    soxr süzgeç gecikmesini kendisi giderir; ilk çıkış örneği ilk giriş örneğiyle hizalıdır.
    """
    if rate_in == rate_out:
        yield from source
        return
    stream = soxr.ResampleStream(rate_in, rate_out, channels, dtype="float32", quality="VHQ")
    produced = 0

    def emit(block: np.ndarray) -> np.ndarray:
        nonlocal produced
        block = block.reshape(-1, channels)[: length - produced]
        produced += len(block)
        return block

    for block in source:
        out = emit(stream.resample_chunk(np.ascontiguousarray(block, dtype=np.float32)))
        if len(out):
            yield out
    out = emit(stream.resample_chunk(np.zeros((0, channels), dtype=np.float32), last=True))
    if len(out):
        yield out
    if produced < length:  # yuvarlama farkı: en çok bir iki örnek
        yield np.zeros((length - produced, channels), dtype=np.float32)


# -- yazma ve ölçüm ---------------------------------------------------------------


def container_for(extension: str, channels: int, frames: int, bytes_per_sample: int) -> str:
    """Dosya boyutuna göre güvenli libsndfile biçimi seçer (4 GB üstü WAV → RF64)."""
    size = channels * frames * bytes_per_sample
    if extension == "wav":
        if size > RIFF_LIMIT:
            return "RF64"
        return "WAVEX" if channels > 2 else "WAV"
    if extension == "aiff" and size > RIFF_LIMIT:
        raise ValueError("AIFF dosyası 4 GB sınırını aşıyor; WAV ya da FLAC seçin.")
    return extension.upper()


class Meter:
    """Akan bloklardan tepe, RMS ve en yüksek kısa süreli (0,4 sn) RMS ölçer."""

    def __init__(self, sample_rate: int) -> None:
        self._window = max(int(sample_rate * 0.4), 1)
        self._energy = 0.0
        self._count = 0
        self._partial = 0.0
        self._partial_count = 0
        self._channels = 1
        self._loudest = 0.0
        self.peak = 0.0

    def add(self, block: np.ndarray) -> None:
        if not len(block):
            return
        self._channels = block.shape[1]
        self.peak = max(self.peak, float(np.abs(block).max()))
        power = np.square(block, dtype=np.float64).sum(axis=1)
        self._energy += float(power.sum())
        self._count += len(power)
        while len(power):
            take = min(self._window - self._partial_count, len(power))
            self._partial += float(power[:take].sum())
            self._partial_count += take
            power = power[take:]
            if self._partial_count == self._window:
                self._close_window()

    def _close_window(self) -> None:
        if self._partial_count:
            self._loudest = max(self._loudest, self._partial / self._partial_count)
        self._partial, self._partial_count = 0.0, 0

    @property
    def rms_db(self) -> float:
        return to_db(math.sqrt(self._energy / (max(self._count, 1) * self._channels)))

    @property
    def loudest_db(self) -> float:
        if self._partial_count and (self._loudest == 0 or self._partial_count > self._window // 2):
            self._close_window()
        return to_db(math.sqrt(self._loudest / self._channels))


def write_float_wav(
    path: Path, source: Iterable[np.ndarray], sample_rate: int, channels: int, frames: int
) -> Meter:
    """32 bit kayan noktalı WAV yazar; yazarken düzey ölçer."""
    meter = Meter(sample_rate)
    with sf.SoundFile(
        str(path), "w", samplerate=sample_rate, channels=channels,
        format=container_for("wav", channels, frames, 4), subtype="FLOAT",
    ) as handle:  # fmt: skip
        for block in source:
            meter.add(block)
            handle.write(block)
    return meter


# -- dalga biçimi ----------------------------------------------------------------------


def peaks(path: Path, points: int) -> list[float]:
    """``points`` eşit aralığın her birinde mutlak tepe değeri (0..1, kanalların en büyüğü)."""
    if points <= 0:
        return []
    try:
        with sf.SoundFile(str(path)) as handle:
            frames = handle.frames
    except sf.LibsndfileError as exc:
        raise AudioDecodeError(f"Ses dosyası okunamadı: {Path(path).name}") from exc
    result = np.zeros(points, dtype=np.float32)
    if frames <= 0:
        return result.tolist()

    if frames < points:
        audio = np.concatenate(list(read_blocks(path)))
        level = np.abs(audio).max(axis=1)
        result = level[np.arange(points) * len(level) // points]
    else:
        offset = 0
        for block in read_blocks(path):
            level = np.abs(block).max(axis=1)
            bins = np.arange(offset, offset + len(level), dtype=np.int64) * points // frames
            starts = np.flatnonzero(np.diff(bins, prepend=-1))
            index = np.minimum(bins[starts], points - 1)
            np.maximum.at(result, index, np.maximum.reduceat(level, starts))
            offset += len(level)
    return [round(float(v), 4) for v in np.clip(result, 0.0, 1.0)]
