"""Tarayıcı için hazırlanan veriler: MP3 192 kb/sn önizlemeler ve dalga biçimi tepeleri.

Tarayıcı bütün kanalları aynı anda çaldığı için bir işin bütün önizlemeleri aynı
örnek sayısına getirilir ve aynı kodlayıcı ayarlarıyla yazılır; böylece MP3
kodlayıcı gecikmesi hepsinde aynıdır.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf

from stemlab import paths
from stemlab.types import JobCancelled

from . import fsutil
from .schemas import finite

log = logging.getLogger("stemlab.server")

SOURCE_PREVIEW = "_source"
# Saklanan tepe sayısı. Daha az nokta istendiğinde komşu değerlerin en büyüğü alınır;
# 4800'ün bölenlerinde (ör. varsayılan 1200) sonuç dosyadan hesaplananla aynıdır.
STORED_POINTS = 4800
_PARALLEL = min(4, os.cpu_count() or 1)

PeakFunction = Callable[[Path, int], list[float]]


def _mp3_rate(sample_rate: int) -> int:
    """192 kb/sn'yi destekleyen MPEG-1 örnek hızları: 32, 44,1 ve 48 kHz."""
    if sample_rate in (32000, 44100, 48000):
        return sample_rate
    return 48000 if sample_rate > 48000 and sample_rate % 48000 == 0 else 44100


def _run_ffmpeg(args: list[str], cancel: threading.Event) -> None:
    proc = subprocess.Popen(
        [paths.ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        stdin=subprocess.DEVNULL,  # penceresiz Windows uygulamasında geçerli bir stdin yoktur
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        **paths.subprocess_kwargs(),
    )
    try:
        while True:
            if cancel.is_set():
                raise JobCancelled
            try:
                _, stderr = proc.communicate(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()  # süreç bitmeden Windows dosyalarını bırakmaz
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode("utf-8", "replace").strip()[-500:] or "ffmpeg hatası")


def _align(frames: int, rate: int) -> list[str]:
    chain = f"aresample={rate},apad=whole_len={frames},atrim=end_sample={frames}"
    return ["-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1", "-af", chain]


def encode_preview(
    src: Path, dst: Path, frames: int, rate: int, channels: int, cancel: threading.Event
) -> None:
    partial = dst.with_suffix(".part")
    codec = ["-ar", str(_mp3_rate(rate)), "-ac", str(min(channels, 2))]
    codec += ["-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"]
    try:
        _run_ffmpeg(["-i", str(src), *_align(frames, rate), *codec, str(partial)], cancel)
        fsutil.replace(partial, dst)
    finally:
        # Kilitliyse asıl hatayı örtmesin; klasörle birlikte silinir.
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def source_peaks(
    source: Path,
    stem: Path,
    workdir: Path,
    points: int,
    peaks: PeakFunction,
    cancel: threading.Event | None = None,
) -> list[float]:
    """Kaynağın tepeleri. Kaynak her biçimde olabildiği için önce WAV'a açılır ve
    zaman ekseni ``stem`` ile aynı uzunluğa getirilir. ``workdir`` çağırana aittir."""
    info = sf.info(str(stem))
    decoded = workdir / "source-decoded.wav"
    codec = ["-c:a", "pcm_f32le", "-f", "wav", "-rf64", "auto"]
    try:
        _run_ffmpeg(
            ["-i", str(source), *_align(info.frames, info.samplerate), *codec, str(decoded)],
            cancel or threading.Event(),
        )
        return clean_peaks(peaks(decoded, points))
    finally:
        with contextlib.suppress(OSError):
            decoded.unlink(missing_ok=True)


def clean_peaks(values: list[float]) -> list[float]:
    return [max(0.0, finite(v, limit=1.0)) for v in values]


def reduce_peaks(stored: list[float], points: int) -> list[float]:
    """``points <= len(stored)`` için, aralığa değen saklı değerlerin en büyüğü."""
    size = len(stored)
    return [max(stored[i * size // points : -(-(i + 1) * size // points)]) for i in range(points)]


def load_peaks(path: Path) -> dict[str, list[float]]:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):  # eski iş ya da eksik dosya: istek anında hesaplanır
        return {}


def build_previews(
    source: Path,
    stems: dict[str, Path],
    job_dir: Path,
    cancel: threading.Event,
    on_progress: Callable[[float], None],
    peaks: PeakFunction,
) -> dict[str, str]:
    """``preview/*.mp3`` ve ``peaks.json`` dosyalarını yazar.

    Üretilemeyen önizlemeleri ``{ad: hata}`` olarak döndürür; üretilemeyen tepeler
    yalnızca günlüğe yazılır, çünkü istek anında yeniden hesaplanabilirler.
    """
    out_dir = job_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    infos = [sf.info(str(path)) for path in stems.values()]
    longest = max(range(len(infos)), key=lambda i: infos[i].frames)
    frames = infos[longest].frames
    rate, channels = infos[0].samplerate, infos[0].channels
    reference = list(stems.values())[longest]
    failures: dict[str, str] = {}
    stored: dict[str, list[float]] = {}

    def peaks_of(name: str, path: Path) -> None:
        if cancel.is_set():
            raise JobCancelled
        if name == SOURCE_PREVIEW:
            stored[name] = source_peaks(path, reference, out_dir, STORED_POINTS, peaks, cancel)
        else:
            stored[name] = clean_peaks(peaks(path, STORED_POINTS))

    inputs = {SOURCE_PREVIEW: source, **stems}
    with ThreadPoolExecutor(_PARALLEL, thread_name_prefix="stemlab-preview") as pool:
        futures = {}
        for name, src in inputs.items():
            target = out_dir / f"{name}.mp3"
            encode = pool.submit(encode_preview, src, target, frames, rate, channels, cancel)
            futures[encode] = ("preview", name)
            futures[pool.submit(peaks_of, name, src)] = ("peaks", name)
        for finished, future in enumerate(as_completed(futures), start=1):
            kind, name = futures[future]
            try:
                future.result()
            except JobCancelled:
                pass
            except Exception as exc:  # noqa: BLE001 - kanallar geçerli, işi düşürmez
                log.error("%s üretilemedi: %s/%s: %s", kind, job_dir.name, name, exc)
                if kind == "preview":
                    failures[name] = str(exc)
            on_progress(finished / len(futures))
    if cancel.is_set():
        raise JobCancelled
    partial = job_dir / "peaks.json.tmp"
    partial.write_text(json.dumps(stored, separators=(",", ":")), "utf-8")
    fsutil.replace(partial, job_dir / "peaks.json")
    return failures
