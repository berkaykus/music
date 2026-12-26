"""Kanalları istenen dosya biçiminde ve düzende yazar."""

from __future__ import annotations

import contextlib
import logging
import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, paths
from .types import ExportOptions, StemFile

log = logging.getLogger(__name__)

LOSSLESS = ("wav", "flac", "aiff")
LOSSY = ("mp3", "m4a", "ogg")
_CODECS = {"mp3": "libmp3lame", "m4a": "aac", "ogg": "libvorbis"}
# MP3 biçimi 48 kHz üstünü tanımlamaz; libvorbis de bu hızlarda bit hızı hedefini reddeder.
_MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
_AAC_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000)
FLAC_MAX_CHANNELS = 8
# Miks tam sayı ya da kayıplı biçimde 0 dBFS'yi aşarsa tepe bu düzeye indirilir.
MIX_CEILING = 10 ** (-0.3 / 20)


def export(
    stems: list[StemFile], out_dir: Path, options: ExportOptions
) -> tuple[list[Path], list[str]]:
    """Dosyaları yazar; (yollar, uyarılar) döndürür. Geçersiz istekte ``ValueError``."""
    _validate(stems, options)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    base = safe_name(options.base_name)

    if options.layout == "separate":
        written = []
        for stem in stems:
            path = out_dir / f"{base} - {stem.name}.{options.format}"
            rate, channels, frames = _shape([stem])
            peak = _write(path, audio.read_blocks(stem.path), rate, channels, frames, options)
            if peak > 1.0 and not _is_float(options):
                warnings.append(
                    f"{stem.name}: tepe düzeyi {audio.to_db(peak):+.1f} dBFS, 0 dBFS üstü "
                    "kırpıldı. Kayıpsız aktarım için WAV 32 bit kayan nokta seçin."
                )
            written.append(path)
    elif options.layout == "multichannel":
        path = out_dir / f"{base} - multitrack.{options.format}"
        rate, _, frames = _shape(stems)
        peak = _write(path, _interleave(stems), rate, 2 * len(stems), frames, options)
        if peak > 1.0 and not _is_float(options):
            warnings.append(
                f"Çok kanallı dosyada tepe düzeyi {audio.to_db(peak):+.1f} dBFS, 0 dBFS üstü "
                "kırpıldı. Kayıpsız aktarım için WAV 32 bit kayan nokta seçin."
            )
        written = [path]
    else:
        path = out_dir / f"{base} - mix.{options.format}"
        rate, _, frames = _shape(stems)
        gain = 1.0
        if not _is_float(options):
            # Tepe, yeniden örneklemeden sonra ölçülür; kırpma orada da oluşabilir.
            target = _target_rate(rate, options)
            peak = 0.0
            for block in audio.resample(
                _mixdown(stems, options), rate, target, 2,
                audio.resampled_length(frames, rate, target),
            ):  # fmt: skip
                peak = max(peak, float(np.abs(block).max()))
            if peak > 1.0:
                gain = MIX_CEILING / peak
                warnings.append(
                    f"Miks 0 dBFS'yi {audio.to_db(peak):.1f} dB aşıyordu; kırpılmaması için bütün "
                    f"miks {-audio.to_db(gain):.1f} dB kısıldı."
                )
        _write(path, _mixdown(stems, options, gain), rate, 2, frames, options)
        written = [path]

    for message in warnings:
        log.warning("Dışa aktarma: %s", message)
    return written, warnings


def safe_name(name: str) -> str:
    """Bütün işletim sistemlerinde geçerli dosya adı öneki."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    # Uzun adlar dosya sistemlerinde 255 bayt sınırına takılır.
    while len(cleaned.encode("utf-8")) > 180:
        cleaned = cleaned[:-1]
    cleaned = cleaned.strip(" .") or "track"
    # Windows'un aygıt adları (uzantılı hâlleri dahil) dosya adı olamaz.
    if re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)", cleaned.split(".")[0].strip(), re.IGNORECASE):
        cleaned = f"_{cleaned}"
    return cleaned


def _is_float(options: ExportOptions) -> bool:
    return options.format in ("wav", "aiff") and options.bit_depth == "32f"


def _validate(stems: list[StemFile], options: ExportOptions) -> None:
    if not stems:
        raise ValueError("Dışa aktarılacak kanal seçilmedi.")
    if options.format not in LOSSLESS + LOSSY:
        raise ValueError(f"Desteklenmeyen biçim: {options.format}")
    if options.bit_depth not in ("16", "24", "32f"):
        raise ValueError(f"Desteklenmeyen bit derinliği: {options.bit_depth}")
    if options.layout not in ("separate", "multichannel", "mixdown"):
        raise ValueError(f"Desteklenmeyen düzen: {options.layout}")
    if options.sample_rate is not None and not 8000 <= options.sample_rate <= 384000:
        raise ValueError(f"Desteklenmeyen örnek hızı: {options.sample_rate}")
    if options.format in LOSSY and not 32 <= options.bitrate_kbps <= 512:
        raise ValueError(f"Desteklenmeyen bit hızı: {options.bitrate_kbps} kb/sn")
    if options.layout == "multichannel":
        if options.format not in ("wav", "flac"):
            raise ValueError("Çok kanallı dosya yalnızca WAV ya da FLAC olabilir.")
        if options.format == "flac" and 2 * len(stems) > FLAC_MAX_CHANNELS:
            raise ValueError("FLAC en çok 8 kanal (4 enstrüman) taşır; WAV seçin.")


def _shape(stems: list[StemFile]) -> tuple[int, int, int]:
    shapes = set()
    for stem in stems:
        info = sf.info(str(stem.path))
        shapes.add((info.samplerate, info.channels, info.frames))
    if len(shapes) != 1:
        raise ValueError("Kanalların örnek hızı, kanal sayısı ya da uzunluğu farklı.")
    return shapes.pop()


def _stereo(block: np.ndarray) -> np.ndarray:
    return np.repeat(block, 2, axis=1) if block.shape[1] == 1 else block


def _interleave(stems: list[StemFile]) -> Iterator[np.ndarray]:
    for parts in zip(*(audio.read_blocks(stem.path) for stem in stems), strict=True):
        yield np.concatenate([_stereo(part) for part in parts], axis=1)


def _mixdown(
    stems: list[StemFile], options: ExportOptions, master: float = 1.0
) -> Iterator[np.ndarray]:
    gains = [master * 10 ** (options.gains_db.get(stem.name, 0.0) / 20) for stem in stems]
    for parts in zip(*(audio.read_blocks(stem.path) for stem in stems), strict=True):
        total = np.zeros((len(parts[0]), 2), dtype=np.float64)
        for part, gain in zip(parts, gains, strict=True):
            total += _stereo(part).astype(np.float64) * gain
        yield total.astype(np.float32)


def _target_rate(source_rate: int, options: ExportOptions) -> int:
    """İstenen hız; biçim o hızı taşıyamıyorsa aynı ailedeki en yakın uygun hız."""
    rate = options.sample_rate or source_rate
    supported = {"mp3": _MP3_RATES, "ogg": _MP3_RATES, "m4a": _AAC_RATES}.get(options.format)
    if not supported or rate in supported:
        return rate
    if rate > supported[-1]:
        family = [r for r in supported if rate % r == 0]
        return family[-1] if family else supported[-1]
    return next(r for r in supported if r >= rate)


def _write(
    path: Path,
    source: Iterable[np.ndarray],
    rate: int,
    channels: int,
    frames: int,
    options: ExportOptions,
) -> float:
    """Örnek hızını çevirip dosyayı yazar; yazılan sinyalin tepe değerini döndürür."""
    target = _target_rate(rate, options)
    length = audio.resampled_length(frames, rate, target)
    peak = 0.0

    def metered() -> Iterator[np.ndarray]:
        nonlocal peak
        for block in audio.resample(source, rate, target, channels, length):
            if len(block):
                peak = max(peak, float(np.abs(block).max()))
                yield block

    # Yarım kalan dosya sonuç gibi görünmesin: önce geçici ada yaz, sonra taşı.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".export-") as tmp:
        partial = Path(tmp) / f"out.{options.format}"
        if options.format in LOSSY:
            _write_lossy(partial, metered(), target, channels, options)
        else:
            _write_lossless(partial, metered(), target, channels, length, options)
        partial.replace(path)
    return peak


def _write_lossless(
    path: Path,
    source: Iterable[np.ndarray],
    rate: int,
    channels: int,
    frames: int,
    options: ExportOptions,
) -> None:
    depth = options.bit_depth
    if options.format == "flac" and depth == "32f":
        depth = "24"
    subtype, width = {"16": ("PCM_16", 2), "24": ("PCM_24", 3), "32f": ("FLOAT", 4)}[depth]
    container = audio.container_for(options.format, channels, frames, width)
    rng = np.random.default_rng(0)  # sabit tohum: aynı girdi aynı dosyayı verir
    with sf.SoundFile(
        str(path), "w", samplerate=rate, channels=channels, format=container, subtype=subtype
    ) as handle:
        for block in source:
            if depth == "32f":
                handle.write(block)
            elif depth == "24":
                handle.write(quantize(block, 24))
            else:
                handle.write(quantize(block, 16, rng if options.dither else None))


def quantize(block: np.ndarray, bits: int, dither: np.random.Generator | None = None) -> np.ndarray:
    """float → tam sayı (16 bit: int16, 24 bit: üst 24 biti dolu int32); taşma kırpılır."""
    scale = float(1 << (bits - 1))
    scaled = block.astype(np.float64) * scale
    if dither is not None:  # TPDF: ±1 LSB üçgen dağılım
        scaled += dither.random(block.shape) - dither.random(block.shape)
    rounded = np.clip(np.rint(scaled), -scale, scale - 1)
    return rounded.astype(np.int16) if bits == 16 else rounded.astype(np.int32) << 8


def _write_lossy(
    path: Path,
    source: Iterable[np.ndarray],
    rate: int,
    channels: int,
    options: ExportOptions,
) -> None:
    bitrate = options.bitrate_kbps
    if options.format == "ogg":
        # libvorbis düşük örnek hızı/mono için yüksek bit hızını reddeder.
        per_channel = 240 if rate >= 44100 else 190 if rate >= 32000 else 86 if rate > 19000 else 42
        bitrate = min(bitrate, per_channel * channels)
    elif options.format == "mp3":
        bitrate = min(bitrate, 320)
    command = [
        paths.ffmpeg_exe(), "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(channels),
        "-i", "pipe:0", "-map_metadata", "-1", "-c:a", _CODECS[options.format],
        "-b:a", f"{bitrate}k", audio.ffmpeg_path(path),
    ]  # fmt: skip
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=errors, **paths.subprocess_kwargs()
        )
        assert process.stdin is not None
        try:
            for block in source:
                data = np.ascontiguousarray(block, dtype="<f4").tobytes()
                try:
                    process.stdin.write(data)
                except OSError:  # ffmpeg erken kapandı; asıl neden hata çıktısında
                    break
            with contextlib.suppress(OSError):
                process.stdin.close()
        except BaseException:
            process.kill()
            process.wait()
            with contextlib.suppress(OSError):
                process.stdin.close()
            raise
        if process.wait() != 0:
            errors.seek(0)
            detail = errors.read().decode("utf-8", "replace").strip()[-500:]
            raise RuntimeError(f"ffmpeg {options.format} yazamadı: {detail}")
