"""Ses okuma, yeniden örnekleme, yazma ve ölçüm yardımcıları.

Her şey float32'dir ve parça parça işlenir; uzun dosyalar belleğe tümüyle alınmaz.
Zaman ekseni bu modülde her zaman ilk eksendir: (örnek, kanal).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import soundfile as sf
import soxr

from . import paths
from .scratch import DiskSpaceError, map_file
from .types import AudioInfo, JobCancelled

BLOCK = 1 << 18  # örnek; 44,1 kHz'de yaklaşık 6 sn
SILENCE_DB = -120.0
# 32 bit boyut alanı olan WAV/AIFF sınırı; üstbilgi payı bırakılır.
RIFF_LIMIT = 4 * 1024**3 - 1024 * 1024
_LOSSLESS_CODECS = ("flac", "alac", "wavpack", "ape", "tta")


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


@dataclass(frozen=True)
class SourceDetails:
    """``AudioInfo`` dışında kalan, yalnızca çözme ve uyarılar için gereken bilgiler."""

    info: AudioInfo
    expected: float | None  # ses akışının bildirilen süresi (sn); güvenilir değilse None
    audio_streams: int
    from_header: bool = False  # ``expected`` WAV üstbilgisinden; ffmpeg'in tahmini değil
    ignore_length: bool = False  # WAV üstbilgisindeki veri boyutu yanlış; dosya sonuna kadar oku


def probe(path: Path) -> AudioInfo:
    """ffprobe ile dosya bilgisi. Ses akışı yoksa ``AudioDecodeError`` fırlatır.

    ``FileNotFoundError`` yalnızca ffprobe kurulu değilse oluşur.
    """
    return probe_details(path).info


def _seconds(value: object) -> float | None:
    """ "12.5" ya da Matroska'nın "00:00:12.5" biçimindeki süre."""
    try:
        total = 0.0
        for part in str(value).split(":"):
            total = total * 60 + float(part)
    except ValueError:
        return None
    return total if math.isfinite(total) else None


def probe_details(path: Path) -> SourceDetails:
    command = [
        paths.ffprobe_exe(), "-v", "error", "-show_streams", "-show_format",
        "-of", "json", "-i", ffmpeg_path(path),
    ]  # fmt: skip
    run = subprocess.run(command, capture_output=True, check=False, **paths.subprocess_kwargs())
    try:
        data = json.loads(run.stdout or b"{}")
    except json.JSONDecodeError:
        data = {}
    every = data.get("streams") or []
    streams = [s for s in every if s.get("codec_type") == "audio"]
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
    if codec.startswith("pcm_") or codec in _LOSSLESS_CODECS:
        bit_depth = _int(stream.get("bits_per_raw_sample")) or _int(stream.get("bits_per_sample"))
    tags: dict[str, str] = {}
    for source in (stream.get("tags"), container.get("tags")):
        tags.update({str(k).lower(): str(v) for k, v in (source or {}).items()})

    expected = _seconds(stream.get("duration"))
    whole = _seconds(container.get("duration"))
    if expected is None:
        # Matroska/WebM: süre etikettedir ve akışın başlangıç kaymasını da içerir.
        # Birden çok akışta kapsayıcının süresi görüntüye ait olabilir; beklenti sayılmaz.
        stream_tags = {str(k).lower(): v for k, v in (stream.get("tags") or {}).items()}
        tagged = _seconds(stream_tags.get("duration"))
        end = tagged if tagged is not None else (whole if len(every) == 1 else None)
        if end is not None:
            expected = max(end - max(_seconds(stream.get("start_time")) or 0.0, 0.0), 0.0)
    duration = expected if expected is not None else (whole or 0.0)

    ignore_length = False
    header = _wav_lengths(path) if container.get("format_name") == "wav" else None
    if header is not None:
        declared, available, ignore_length = header
        if ignore_length:
            duration = available
        expected = declared
    return SourceDetails(
        info=AudioInfo(
            duration=max(duration, 0.0),
            sample_rate=sample_rate,
            channels=channels,
            codec=codec,
            bit_depth=bit_depth or None,
            title=tags.get("title") or None,
            artist=tags.get("artist") or None,
        ),
        expected=expected if expected else None,
        audio_streams=len(streams),
        from_header=header is not None,
        ignore_length=ignore_length,
    )


def _wav_lengths(path: Path) -> tuple[float | None, float, bool] | None:
    """PCM WAV üstbilgisindeki süre, dosyadaki verinin süresi ve üstbilgi yanlış mı.

    ffprobe eksik dosyada süreyi dosya boyuna göre kısaltır, olduğundan küçük yazılmış veri
    boyutunda ise sesin gerisini yok sayar; ikisi de ancak üstbilgiye bakılarak anlaşılır.
    Boyutu bilinmeden yazılmış (0 ya da en büyük değerli) dosyalarda bildirilen süre None'dır.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        if handle.read(4) != b"RIFF" or handle.seek(8) != 8 or handle.read(4) != b"WAVE":
            return None
        byte_rate = 0
        while True:
            head = handle.read(8)
            if len(head) < 8:
                return None
            name, length = head[:4], int.from_bytes(head[4:], "little")
            start = handle.tell()
            if name == b"data":
                break
            if name == b"fmt ":
                fmt = handle.read(16)
                if len(fmt) < 16 or int.from_bytes(fmt[:2], "little") not in (1, 3, 0xFFFE):
                    return None
                byte_rate = int.from_bytes(fmt[8:12], "little")
            handle.seek(start + length + (length & 1))
        if byte_rate <= 0:
            return None
        available = size - start
        if length == 0 or length >= 0x7FFFF000:
            return None, available / byte_rate, False
        if length >= available:
            return length / byte_rate, available / byte_rate, False
        # Verinin ardında geçerli bölümler (etiket, işaret) varsa boyut doğrudur.
        position = start + length + (length & 1)
        while size - position >= 8:
            handle.seek(position)
            head = handle.read(8)
            step = int.from_bytes(head[4:], "little")
            known = all(32 <= byte < 127 for byte in head[:4])
            if not known or step > size - position:
                break
            position += 8 + step + (step & 1)
    # Bir saniyeden kısa kalıntı (ör. dosya sonundaki ID3 etiketi) ses sayılmaz.
    wrong = size - position > byte_rate
    return length / byte_rate, (available if wrong else length) / byte_rate, wrong


def ffmpeg_path(path: Path) -> str:
    """ffmpeg/ffprobe'a verilecek yol.

    Linux ve macOS'ta "file:" öneki, içinde ':' geçen adların protokol sanılmasını önler.
    Windows'ta dosya adında ':' olamaz ve ffmpeg "C:\\..." yolunu olduğu gibi tanır.
    """
    if os.name == "nt":
        return str(Path(path).absolute())
    return f"file:{Path(path).absolute()}"


def _tr(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


@dataclass
class _DecodeLog:
    """ffmpeg günlüğünden çıkarılanlar."""

    errors: list[str]
    silence: int = 0  # zaman damgası boşluklarına eklenen sessizlik (örnek)
    decoded: int | None = None  # doldurmadan önce çözücüden çıkan örnek sayısı (kanal başına)
    estimated: bool = False  # bildirilen süre bit hızından tahmin
    disk_full: bool = False


def _read_log(handle: IO[bytes]) -> _DecodeLog:
    result = _DecodeLog([])
    handle.seek(0)
    for line in handle:
        added = re.search(rb"adding (\d+) audio samples of silence", line)
        counted = re.search(rb"Number of samples: (\d+)", line)
        if added:
            result.silence += int(added[1])
        elif counted:
            result.decoded = int(counted[1])
        elif b"Estimating duration from bitrate" in line:
            result.estimated = True
        elif b"[error]" in line or b"[fatal]" in line:
            result.disk_full |= b"No space left on device" in line
            if len(result.errors) < 100:
                text = line.decode("utf-8", "replace").strip()
                result.errors.append(re.split(r"\[(?:error|fatal)\] ", text)[-1])
    return result


def _run_decoder(
    command: list[str], raw: Path, limit: int | None, cancel: threading.Event | None
) -> tuple[int | None, _DecodeLog]:
    """ffmpeg'i çalıştırır. Çıktı ``limit`` baytı aşarsa durdurur ve kod olarak None verir."""
    code: int | None
    with tempfile.TemporaryFile(dir=raw.parent) as errors:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            **paths.subprocess_kwargs(),
        )  # fmt: skip
        try:
            while True:
                try:
                    code = process.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        raise JobCancelled("İş iptal edildi") from None
                    if limit is not None and raw.exists() and raw.stat().st_size > limit:
                        code = None
                        break
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        return code, _read_log(errors)


def decode(
    path: Path, details: SourceDetails, workdir: Path, cancel: threading.Event | None = None
) -> tuple[np.ndarray, list[str]]:
    """Dosyayı (n, kanal) float32 memmap olarak çözer; (ses, uyarılar) döndürür.

    2'den çok kanal stereoya indirilir. Çözülemeyen bölümler, dosyanın zaman damgaları
    elveriyorsa aynı uzunlukta sessizlikle doldurulur; sağlam dosyada çıktı bit düzeyinde
    değişmez.
    """
    info, name = details.info, Path(path).name
    channels = min(info.channels, 2)
    raw = workdir / "source.f32"
    # Mono ve stereoda kanallar olduğu gibi alınır: hoparlör etiketi (ör. "arka sol/sağ")
    # ffmpeg'in kanalları karıştırmasına ya da çözmeyi reddetmesine yol açmasın.
    direct = {
        1: "channelmap=map=0:channel_layout=mono",
        2: "channelmap=map=0|1:channel_layout=stereo",
    }
    # Hoparlör düzeni bilinmeyen çok kanallı dosyada tek/çift kanallar sola/sağa ortalanır.
    sides = ("+".join(f"c{c}" for c in range(first, info.channels, 2)) for first in (0, 1))
    pairs = "pan=stereo|" + "|".join(f"c{i}<{side}" for i, side in enumerate(sides))
    # Hatalı zaman damgası saatlerce sessizlik ekletebilir; makul sınırı aşarsa doldurmadan çöz.
    limit = int((info.duration * 1.5 + 60) * info.sample_rate * channels * 4)

    def attempt(layout: str | None, fill: bool) -> tuple[int | None, _DecodeLog]:
        raw.unlink(missing_ok=True)
        # Doldurulan sessizliğin uzunluğu, doldurmadan önceki örnek sayısından (astats)
        # hesaplanır: ffmpeg'in "sessizlik eklendi" iletisi her sürümde yazılmaz.
        count = "astats=metadata=0:measure_perchannel=none:measure_overall=Number_of_samples"
        filters = [layout, *([count, "aresample=async=1"] if fill else [])]
        filters = [f for f in filters if f]
        command = [
            paths.ffmpeg_exe(), "-nostdin", "-nostats", "-loglevel", "level+verbose", "-y",
            *(["-f", "wav", "-ignore_length", "1"] if details.ignore_length else []),
            "-i", ffmpeg_path(path), "-map", "0:a:0", *(["-af", ",".join(filters)] if filters else []),
            "-ac", str(channels), "-ar", str(info.sample_rate), "-c:a", "pcm_f32le", "-f", "f32le",
            ffmpeg_path(raw),
        ]  # fmt: skip
        return _run_decoder(command, raw, limit if fill else None, cancel)

    layout = direct.get(info.channels)
    fill = info.duration > 0
    code, report = attempt(layout, fill)
    if code is None:
        fill = False
        code, report = attempt(layout, fill)
    frames = raw.stat().st_size // (4 * channels) if raw.exists() else 0
    if frames == 0 and code != 0 and not report.disk_full and info.channels > 2:
        code, report = attempt(pairs, fill)
        frames = raw.stat().st_size // (4 * channels) if raw.exists() else 0

    if report.disk_full:
        raise DiskSpaceError(
            "Diskte yer kalmadı; ses dosyası çözülemedi. Yer açıp yeniden deneyin."
        )
    reason = f" ({report.errors[-1]})" if report.errors else ""
    if frames == 0:
        if info.channels > 2:
            raise AudioDecodeError(
                f"{info.channels} kanallı ses dosyası stereoya indirilemedi: {name}. "
                f"Dosyayı stereo olarak kaydedip yeniden deneyin.{reason}"
            )
        raise AudioDecodeError(f"Ses dosyası çözülemedi: {name}{reason}")
    seconds = frames / info.sample_rate
    if report.decoded is not None:
        filled = frames - report.decoded
        report.silence = filled if filled >= 0.02 * info.sample_rate else 0
    if code != 0:
        raise AudioDecodeError(
            f"Ses dosyası sonuna kadar çözülemedi: {name}. Yalnızca ilk {_tr(seconds)} sn "
            f"okunabildi; dosya hasarlı olabilir.{reason}"
        )

    audio = map_file(raw, (frames, channels), np.float32, "r+")
    replaced = 0
    for start in range(0, frames, BLOCK):
        block = audio[start : start + BLOCK]
        bad = block.size - int(np.count_nonzero(np.isfinite(block)))
        if bad:
            replaced += bad
            audio[start : start + BLOCK] = finite(block)
    return audio, _decode_warnings(details, report, seconds, replaced)


def _decode_warnings(
    details: SourceDetails, report: _DecodeLog, seconds: float, replaced: int
) -> list[str]:
    warnings: list[str] = []
    expected = None if report.estimated and not details.from_header else details.expected
    if details.ignore_length:
        warnings.append(
            "Kaynak WAV dosyasının üstbilgisindeki ses uzunluğu yanlış; ses, dosyanın sonuna "
            f"kadar okundu ({_tr(seconds)} sn)."
        )
        expected = None
    # Kayıplı biçimlerde kodlayıcı payı süreyi birkaç on ms oynatır. Kayıpsız biçimde ya da
    # çözücü hata bildirdiyse daha küçük fark da eksik ses demektir.
    codec = details.info.codec
    exact = bool(report.errors) or codec in _LOSSLESS_CODECS or codec.startswith("pcm_")
    tolerance = 0.06 if exact else max(0.1, 0.005 * (expected or 0.0))
    if expected is not None and expected - seconds > tolerance:
        digits = 1 if expected - seconds >= 0.1 else 2
        warnings.append(
            "Kaynak dosya hasarlı ya da eksik olabilir: beklenen süre "
            f"{_tr(expected, digits)} sn, çözülen {_tr(seconds, digits)} sn. Kanallar hasarlı "
            "bölümden sonra özgün kayda göre kaymış olabilir."
        )
    elif report.errors and not report.silence:
        warnings.append(
            "Kaynak dosya çözülürken hatalarla karşılaşıldı; dosya hasarlı olabilir. Sonucu dinleyerek "
            "denetleyin."
        )
    if report.silence:
        gap = report.silence / details.info.sample_rate
        warnings.append(
            f"Kaynak dosyada okunamayan ya da eksik bölümler var; toplam {_tr(gap, 2)} sn sessizlikle "
            "dolduruldu. Kanalların özgün kayda göre hizası korundu."
        )
    if replaced:
        warnings.append(
            f"Kaynak dosyada {replaced} geçersiz örnek değeri (NaN/sonsuz) vardı; sıfırla değiştirildi."
        )
    return warnings


def finite(block: np.ndarray) -> np.ndarray:
    """NaN ve sonsuz değerleri sıfırlar; hepsi sonluysa diziyi olduğu gibi döndürür."""
    if np.isfinite(block).all():
        return block
    return np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)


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
        block = finite(block)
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


@contextlib.contextmanager
def write_errors(folder: Path) -> Iterator[None]:
    """libsndfile dolu diski yalnızca "System error." diye bildirir; anlaşılır hataya çevirir."""
    try:
        yield
    except sf.LibsndfileError as exc:
        if shutil.disk_usage(folder).free < 8 << 20:
            raise DiskSpaceError("Diskte yer kalmadı; ses dosyası yazılamadı.") from exc
        raise RuntimeError(f"Ses dosyası yazılamadı ({exc}).") from exc


def write_float_wav(
    path: Path, source: Iterable[np.ndarray], sample_rate: int, channels: int, frames: int
) -> Meter:
    """32 bit kayan noktalı WAV yazar; yazarken düzey ölçer."""
    meter = Meter(sample_rate)
    with (
        write_errors(Path(path).parent),
        sf.SoundFile(
            str(path), "w", samplerate=sample_rate, channels=channels,
            format=container_for("wav", channels, frames, 4), subtype="FLOAT",
        ) as handle,
    ):  # fmt: skip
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
