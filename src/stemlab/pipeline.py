"""Ayırma işinin tamamı: çözme → model geçişleri → artık kanal → alt kanallar → ölçüm."""

from __future__ import annotations

import logging
import math
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import audio
from .backends.base import MODEL_SAMPLE_RATE, Backend, check_cancel
from .models import MODELS
from .presets import DRUM_SPLIT, PRESETS, VOCAL_SPLIT, Pass
from .scratch import release_frames, remove, scratch_array
from .types import (
    DRUM_SUBSTEMS,
    MAIN_STEMS,
    VOCAL_SUBSTEMS,
    AudioInfo,
    ProgressCallback,
    ProgressEvent,
    SeparationOptions,
    SeparationResult,
    StemFile,
)

log = logging.getLogger(__name__)

# Bir kanalın "boş" sayılması: en yüksek 0,4 sn'lik bölümü bile miksin en yüksek bölümünün
# bu kadar altında. Ölçümde şarkıda olmayan kanallar -61…-88 dB, en kısık gerçek kanal -21 dB.
SILENT_RELATIVE_DB = -50.0
SILENT_FLOOR_DB = -100.0  # mutlak (dBFS)


class _Progress:
    """Aşama paylarını tek bir monoton 0..1 değerine çevirir."""

    def __init__(self, callback: ProgressCallback | None, total: float) -> None:
        self._callback = callback
        self._total = max(total, 1e-9)
        self._done = 0.0
        self._last = 0.0
        self._sent: tuple[str, str] | None = None
        self._stage, self._message, self._cost = "decode", "", 0.0

    def begin(self, stage: str, message: str, cost: float) -> None:
        self._done += self._cost
        self._stage, self._message, self._cost = stage, message, cost
        self.update(0.0)

    def update(self, fraction: float, message: str | None = None) -> None:
        if self._callback is None:
            return
        value = (self._done + self._cost * min(max(fraction, 0.0), 1.0)) / self._total
        value = min(max(value, self._last), 0.999)
        event = (self._stage, message or self._message)
        if value - self._last < 0.001 and event == self._sent:
            return
        self._last, self._sent = value, event
        self._callback(ProgressEvent(value, *event))

    def finish(self) -> None:
        if self._callback is not None:
            self._callback(ProgressEvent(1.0, "finalize", "Tamamlandı"))


class _Job:
    def __init__(
        self,
        backend: Backend,
        workdir: Path,
        device: str,
        progress: _Progress,
        cancel: threading.Event | None,
    ) -> None:
        self.backend = backend
        self.workdir = workdir
        self.device = device
        self.progress = progress
        self.cancel = cancel

    def run_pass(self, step: Pass, mix: np.ndarray) -> dict[str, np.ndarray]:
        """Modeli çalıştırır.

        Bazı modellerin sonucu giriş düzeyine bağlıdır. Giriş, tepesi 0,5–1 aralığına
        gelecek biçimde 2'nin kuvvetiyle çarpılır ve çıkış aynı sayıya bölünür; kayan
        noktada ikisi de kayıpsız olduğundan kazanç birebir korunur.
        """
        peak = max((float(np.abs(b).max()) for b in _columns(mix)), default=0.0)
        shift = -max(min(math.frexp(peak)[1], 20), -20) if peak > 0 else 0
        source = mix
        if shift:
            source = scratch_array(self.workdir, mix.shape)
            _transform(source, lambda s: np.ldexp(mix[:, s], shift))
        estimates = self.backend.run(
            step.model, source, self.workdir,
            device=self.device, overlap=step.overlap, cancel=self.cancel,
            progress=self.progress.update,
            notify=lambda message: self.progress.update(0.0, message),
        )  # fmt: skip
        if shift:
            for estimate in estimates.values():
                _transform(estimate, lambda s, e=estimate: np.ldexp(e[:, s], -shift))
        return estimates


def _slices(length: int) -> list[slice]:
    return [slice(s, min(s + audio.BLOCK, length)) for s in range(0, length, audio.BLOCK)]


def _columns(array: np.ndarray):
    return (np.asarray(array[:, s]) for s in _slices(array.shape[1]))


def _transform(target: np.ndarray, compute: Callable[[slice], np.ndarray]) -> None:
    for s in _slices(target.shape[1]):
        target[:, s] = compute(s)


def _to_model_rate(source: np.ndarray, rate: int, workdir: Path) -> np.ndarray:
    """(n, kanal) kaynak → (2, m) 44,1 kHz model girişi; mono çiftlenir."""
    frames, channels = source.shape
    length = audio.resampled_length(frames, rate, MODEL_SAMPLE_RATE)
    result = scratch_array(workdir, (2, length))
    offset = 0
    stream = audio.resample(audio.blocks(source), rate, MODEL_SAMPLE_RATE, channels, length)
    for block in stream:
        result[:, offset : offset + len(block)] = block.T  # mono: (1, n) iki kanala yayılır
        offset += len(block)
    return result


def _write_group(
    estimates: dict[str, np.ndarray],
    names: tuple[str, ...],
    parent: np.ndarray,
    rate: int,
    out_dir: Path,
    workdir: Path,
    parent_name: str | None,
    reference_db: float,
    cancel: threading.Event | None,
) -> list[StemFile]:
    """Kanalları kaynak biçimine çevirip yazar; ``names`` içindeki son kanal artıktır.

    Artık, dosyaya yazılan float32 değerlerden hesaplanır: toplam, ``parent`` ile
    kayan nokta yuvarlaması dışında birebir aynıdır.
    """
    frames, channels = parent.shape
    # float64 toplam: altı float32 kanalın toplanmasındaki yuvarlama birikmesin.
    total = scratch_array(workdir, parent.shape, np.float64)
    stems: list[StemFile] = []

    def tracked(estimate: np.ndarray):
        offset = 0
        model_blocks = (
            b.T if channels == 2 else b.mean(axis=0, dtype=np.float64)[:, None]
            for b in _columns(estimate)
        )
        for block in audio.resample(model_blocks, MODEL_SAMPLE_RATE, rate, channels, frames):
            check_cancel(cancel)
            block = np.asarray(block, dtype=np.float32)
            total[offset : offset + len(block)] += block
            offset += len(block)
            yield block

    def remainder():
        for start in range(0, frames, audio.BLOCK):
            piece = slice(start, start + audio.BLOCK)
            yield (parent[piece].astype(np.float64) - total[piece]).astype(np.float32)

    for name in names:
        check_cancel(cancel)
        source = remainder() if name == names[-1] else tracked(estimates[name])
        path = out_dir / f"{name}.wav"
        meter = audio.write_float_wav(path, source, rate, channels, frames)
        loudest = meter.loudest_db
        stems.append(
            StemFile(
                name=name,
                path=path,
                parent=parent_name,
                peak=meter.peak,
                rms_db=meter.rms_db,
                silent=loudest < SILENT_FLOOR_DB or loudest < reference_db + SILENT_RELATIVE_DB,
            )
        )
    return stems


def _reconstruction_error_db(stems: list[StemFile], source: np.ndarray) -> float:
    """Yazılan dosyaların toplamı ile kaynak arasındaki en büyük fark (dBFS)."""
    worst, offset = 0.0, 0
    for parts in zip(*(audio.read_blocks(stem.path) for stem in stems), strict=True):
        total = np.sum(np.stack(parts), axis=0, dtype=np.float64)
        worst = max(worst, float(np.abs(total - source[offset : offset + len(total)]).max()))
        offset += len(total)
    if offset != source.shape[0]:
        raise RuntimeError("Kanal uzunluğu kaynakla eşleşmiyor.")
    return 20 * math.log10(worst) if worst > 0 else -300.0


def _estimate_main(job: _Job, passes: tuple[Pass, ...], mix: np.ndarray, seconds: float):
    """Ön ayarın geçişlerini çalıştırıp kanal başına ağırlıklı ortalamayı döndürür."""
    results: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}
    for index, step in enumerate(passes):
        check_cancel(job.cancel)
        suffix = f" ({index + 1}/{len(passes)})" if len(passes) > 1 else ""
        job.progress.begin(
            "separate", f"Enstrümanlar ayrılıyor{suffix}…", _pass_cost(step, seconds)
        )
        source = mix
        if step.source == "instrumental":
            source = scratch_array(job.workdir, mix.shape)
            _transform(source, lambda s: mix[:, s] - results["vocals"][:, s])
        estimates = job.run_pass(step, source)
        for name, weight in step.take.items():
            estimate = estimates[name]
            if name not in results:
                results[name], weights[name] = estimate, weight
                continue
            merged, previous = results[name], weights[name]
            weights[name] = previous + weight
            _transform(
                merged,
                lambda s, m=merged, e=estimate, p=previous, w=weight: (
                    (m[:, s] * p + e[:, s] * w) / (p + w)
                ),
            )
    return results


def _pass_cost(step: Pass, seconds: float) -> float:
    # Sabit pay: model yükleme. Çok kısa dosyada da ilerleme anlamlı kalsın.
    return 2.0 + MODELS[step.model].cost * step.overlap / 2 * max(seconds, 3.0)


def separate(
    backend: Backend,
    input_path: Path,
    out_dir: Path,
    options: SeparationOptions,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> SeparationResult:
    """Kaynağı ayırır. Hata ya da iptalde ``out_dir`` içinde yarım dosya bırakmaz."""
    if options.preset not in PRESETS:
        raise ValueError(f"Bilinmeyen ön ayar: {options.preset}")
    device = backend.resolve_device(options.device)
    info = audio.probe(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(dir=out_dir, prefix=".work-"))
    leftovers = [workdir]
    try:
        return _separate(
            backend, input_path, out_dir, workdir, info, device, options, progress, cancel
        )
    except BaseException as error:
        names = (*MAIN_STEMS, *DRUM_SUBSTEMS, *VOCAL_SUBSTEMS)
        leftovers += [out_dir / f"{name}.wav" for name in names]
        release_frames(error)
        raise
    finally:
        remove(leftovers)


def _separate(
    backend: Backend,
    input_path: Path,
    out_dir: Path,
    workdir: Path,
    info: AudioInfo,
    device: str,
    options: SeparationOptions,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
) -> SeparationResult:
    started = time.monotonic()
    preset = PRESETS[options.preset]

    splits: list[tuple[str, str, str, Pass, tuple[str, ...]]] = []
    if options.split_drums:
        splits.append(("drums", "split_drums", "Davul parçaları ayrılıyor…", DRUM_SPLIT,
                       DRUM_SUBSTEMS))  # fmt: skip
    if options.split_vocals:
        splits.append(("vocals", "split_vocals", "Ana ve geri vokal ayrılıyor…", VOCAL_SPLIT,
                       VOCAL_SUBSTEMS))  # fmt: skip

    io_cost = 0.5 + 0.02 * info.duration
    total_cost = (
        2 * io_cost
        + sum(_pass_cost(p, info.duration) for p in preset.passes)
        + sum(_pass_cost(s[3], info.duration) for s in splits)
    )
    tracker = _Progress(progress, total_cost)
    warnings: list[str] = []

    written: list[StemFile] = []
    check_cancel(cancel)
    tracker.begin("decode", "Dosya okunuyor…", io_cost)
    source = audio.decode(input_path, info, workdir)
    frames = source.shape[0]
    rate = info.sample_rate
    info = replace(info, duration=frames / rate)
    if info.channels > 2:
        warnings.append(
            f"Kaynak {info.channels} kanallı; stereoya indirilerek işlendi. "
            "Kanalların toplamı stereo indirgemeye eşittir."
        )
    meter = audio.Meter(rate)
    for block in audio.blocks(source):
        meter.add(block)
    reference_db = meter.loudest_db
    mix = _to_model_rate(source, rate, workdir)
    seconds = info.duration
    job = _Job(backend, workdir, device, tracker, cancel)

    silent_source = meter.peak == 0.0
    if silent_source:
        warnings.append("Kaynak dosya tamamen sessiz; model çalıştırılmadı.")
        empty = scratch_array(workdir, mix.shape)
        estimates = {name: empty for name in MAIN_STEMS[:-1]}
    else:
        estimates = _estimate_main(job, preset.passes, mix, seconds)
    check_cancel(cancel)
    tracker.begin("finalize", "Kanallar yazılıyor…", io_cost)
    main = _write_group(
        estimates, MAIN_STEMS, source, rate, out_dir, workdir, None, reference_db, cancel
    )
    written += main
    by_name = {stem.name: stem for stem in main}

    for parent_name, stage, message, step, names in splits:
        check_cancel(cancel)
        tracker.begin(stage, message, _pass_cost(step, seconds))
        parent = scratch_array(workdir, source.shape)
        offset = 0
        for block in audio.read_blocks(by_name[parent_name].path):
            parent[offset : offset + len(block)] = block
            offset += len(block)
        if by_name[parent_name].silent:
            # Boş kanalı modele vermek yalnızca gürültüyü dağıtır.
            empty = scratch_array(workdir, mix.shape)
            parts = {name: empty for name in names[:-1]}
        else:
            parts = job.run_pass(step, estimates[parent_name])
        written += _write_group(
            parts, names, parent, rate, out_dir, workdir, parent_name, reference_db, cancel
        )

    check_cancel(cancel)
    error_db = _reconstruction_error_db(main, source)
    used = [] if silent_source else [MODELS[p.model].filename for p in preset.passes]
    used += [MODELS[s[3].model].filename for s in splits if not by_name[s[0]].silent]
    tracker.finish()
    return SeparationResult(
        source=info,
        stems=written,
        preset=preset.id,
        models=list(dict.fromkeys(used)),
        device=device,
        elapsed_seconds=time.monotonic() - started,
        reconstruction_error_db=error_db,
        warnings=warnings,
    )
