"""Ayırma işinin tamamı: çözme → model geçişleri → artık kanal → alt kanallar → ölçüm."""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import audio
from .backends.base import MODEL_SAMPLE_RATE, Backend, check_cancel
from .backends.sharing import share
from .models import MODELS
from .presets import PRESETS, SPLITS, Pass, Split
from .scratch import DiskSpaceError, release_frames, remove, scratch_array
from .types import (
    MAIN_STEMS,
    SUBSTEM_PARENTS,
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

    def skip(self, cost: float) -> None:
        """Yapılmayacak bir aşamanın payını toplamdan düşer; ilerleme yalnızca ileri gider."""
        self._total = max(self._total - cost, 1e-9)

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
        self.invalid: set[str] = set()  # modelin NaN/sonsuz ürettiği kanallar

    def run_pass(self, step: Pass, mix: np.ndarray, used: set[str]) -> dict[str, np.ndarray]:
        """Modeli çalıştırır; ``used`` sonucu kullanılacak kanallardır.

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
        invalid: set[str] = set()
        estimates = self.backend.run(
            step.model, source, self.workdir,
            device=self.device, overlap=step.overlap, cancel=self.cancel,
            progress=self.progress.update,
            notify=lambda message: self.progress.update(0.0, message),
            on_invalid=invalid.add,
        )  # fmt: skip
        for name, estimate in estimates.items():
            for s in _slices(estimate.shape[1]):
                block = estimate[:, s]
                if not np.isfinite(block).all():
                    estimate[:, s] = audio.finite(block)
                    invalid.add(name)
        self.invalid |= invalid & used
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


def _to_model_rate(
    source: np.ndarray, rate: int, workdir: Path, cancel: threading.Event | None = None
) -> np.ndarray:
    """(n, kanal) kaynak → (2, m) 44,1 kHz model girişi; mono çiftlenir."""
    frames, channels = source.shape
    length = audio.resampled_length(frames, rate, MODEL_SAMPLE_RATE)
    result = scratch_array(workdir, (2, length))
    offset = 0
    stream = audio.resample(audio.blocks(source), rate, MODEL_SAMPLE_RATE, channels, length)
    for block in stream:
        check_cancel(cancel)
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
        gap = float(np.abs(total - source[offset : offset + len(total)]).max())
        worst = max(worst, gap if math.isfinite(gap) else math.inf)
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
        estimates = job.run_pass(step, source, set(step.take) - {MAIN_STEMS[-1]})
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


def _add_remainder(estimates: dict[str, np.ndarray], mix: np.ndarray, workdir: Path) -> None:
    """Artık ana kanalı ("other") model örnek hızında hesaplayıp ``estimates`` içine koyar."""
    remainder = scratch_array(workdir, mix.shape)
    _transform(
        remainder,
        lambda s: mix[:, s] - sum(estimates[name][:, s] for name in MAIN_STEMS[:-1]),
    )
    estimates[MAIN_STEMS[-1]] = remainder


def _sustained_db(estimate: np.ndarray, seconds: float = 2.0) -> float:
    """Kanalın toplam ``seconds`` boyunca ulaştığı düzey (dBFS, 0,4 sn'lik bölümlerle).

    En yüksek bölüm yerine bu kullanılır: uzun şarkıda modelin tek bir ana takılıp verdiği
    kısa ses, enstrümanın var olduğu anlamına gelmez. Kısa dosyada bölümlerin dörtte biri aranır.
    """
    window = int(MODEL_SAMPLE_RATE * 0.4)
    length = estimate.shape[1]
    powers = [
        float(np.square(estimate[:, s : s + window], dtype=np.float64).mean())
        for s in range(0, max(length - window // 2, 1), window)
    ]
    rank = min(round(seconds / 0.4), -(-len(powers) // 4))
    return audio.to_db(math.sqrt(sorted(powers, reverse=True)[rank - 1]))


def _run_split(
    job: _Job,
    split: Split,
    parent_stem: StemFile,
    estimate: np.ndarray,
    shape: tuple[int, int],
    rate: int,
    out_dir: Path,
    reference_db: float,
    drop_absent: bool,
) -> list[StemFile]:
    """Bir üst kanalı böler. Şarkıda bulunmayan alt kanal yazılmaz; sesi artık kanalda kalır.

    ``drop_absent`` yanlışsa bu yalnızca eşiği tanımlı kanallara (``split.presence``) uygulanır.
    Hiç alt kanal bulunmazsa boş liste döner: tek başına artık, üst kanalın kopyası olurdu.
    """
    names = split.names[:-1]
    if parent_stem.silent:
        # Boş kanalı modele vermek yalnızca gürültüyü dağıtır.
        empty = scratch_array(job.workdir, estimate.shape)
        parts = {name: empty for name in names}
    else:
        parts = job.run_pass(split.step, estimate, set(names))
        limits = {name: SILENT_RELATIVE_DB for name in names} if drop_absent else {}
        limits.update(split.presence)
        names = tuple(
            name
            for name in names
            if name not in limits or _sustained_db(parts[name]) >= reference_db + limits[name]
        )
        if not names:
            return []
        if drop_absent and split.remainder_presence is not None:
            rest = scratch_array(job.workdir, estimate.shape)
            _transform(rest, lambda s: estimate[:, s] - sum(parts[n][:, s] for n in names))
            if _sustained_db(rest) < reference_db + split.remainder_presence:
                return []  # üst kanalın tamamı alt kanallarda; bölmek yalnızca kopya üretirdi
        if split.shared:
            parts = share(estimate, {n: parts[n] for n in names}, job.workdir, job.cancel)

    parent = scratch_array(job.workdir, shape)
    offset = 0
    for block in audio.read_blocks(parent_stem.path):
        parent[offset : offset + len(block)] = block
        offset += len(block)
    return _write_group(
        parts, (*names, split.names[-1]), parent, rate, out_dir, job.workdir, split.parent,
        reference_db, job.cancel,
    )  # fmt: skip


def _pass_cost(step: Pass, seconds: float) -> float:
    # Sabit pay: model yükleme. Çok kısa dosyada da ilerleme anlamlı kalsın.
    return 2.0 + MODELS[step.model].cost * step.overlap / 2 * max(seconds, 3.0)


def _wanted_splits(options: SeparationOptions) -> list[Split]:
    """İstenen alt ayırmalar. Otomatik kipte vokal ve diğer kanalınınkiler adaydır; boş üst
    kanalınkiler sonra elenir. Davul, otomatik kipte de yalnızca açıkça istenirse bölünür."""
    return [
        s
        for s in SPLITS
        if getattr(options, s.option) or (options.auto_split and s.option != "split_drums")
    ]


def stem_names(options: SeparationOptions) -> list[str]:
    """Bu seçeneklerle üretilebilecek kanallar, yazılma sırasıyla.

    Otomatik kipte ve "diğer" ayrımında şarkıda bulunmayan alt kanallar üretilmez.
    """
    names = list(MAIN_STEMS)
    for split in _wanted_splits(options):
        names += split.names
    return names


def scratch_bytes(info: AudioInfo, options: SeparationOptions) -> int:
    """İşin diskte aynı anda tutacağı en çok yer (bayt).

    Ara diziler iş bitene kadar silinmez; bu yüzden her adımın yazdığı toplanır.
    """
    stereo = 2 * 4  # (2, n) float32, örnek başına bayt
    at_source = 4 * min(info.channels, 2) * info.duration * info.sample_rate
    at_model = stereo * info.duration * MODEL_SAMPLE_RATE

    def model(step: Pass) -> float:
        # Düzeyi ayarlanmış giriş ve modelin bütün çıkışları (en az iki kanal varsayılır).
        return (1 + max(len(MODELS[step.model].stems), 2)) * at_model

    total = at_source + at_model  # çözülmüş kaynak ve model girişi
    for step in PRESETS[options.preset].passes:
        total += model(step) + (at_model if step.source == "instrumental" else 0)
    total += (2 + len(MAIN_STEMS)) * at_source  # float64 toplam ve kanal dosyaları
    for split in _wanted_splits(options):
        total += model(split.step) + (3 + len(split.names)) * at_source
        if split.shared:
            total += len(split.names) * at_model  # model girişi ve paylaştırılmış kanallar
    return int(total)


def _check_disk_space(out_dir: Path, info: AudioInfo, options: SeparationOptions) -> None:
    need, free = scratch_bytes(info, options), shutil.disk_usage(out_dir).free
    if free < need:
        raise DiskSpaceError(
            f"Diskte yeterli yer yok: bu iş için yaklaşık {_gb(need)} GB boş alan gerekiyor, "
            f"{_gb(free)} GB var ({out_dir}). Yer açın ya da alt ayırmaları kapatın."
        )


def _gb(size: int) -> str:
    return f"{size / 1e9:.1f}".replace(".", ",")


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
    details = audio.probe_details(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in stem_names(options):
        target = out_dir / f"{name}.wav"
        if target.exists() and target.samefile(input_path):
            raise ValueError(
                f"Çıktı dosyası kaynak dosyanın üzerine yazılacaktı: {target}. "
                "Başka bir çıktı klasörü seçin."
            )
    _check_disk_space(out_dir, details.info, options)
    workdir = Path(tempfile.mkdtemp(dir=out_dir, prefix=".work-"))
    leftovers = [workdir]
    try:
        # Kanallar önce iş klasörüne yazılır: hata ya da iptalde out_dir'de önceden bulunan
        # aynı adlı dosyalara dokunulmamış olur.
        result = _separate(backend, input_path, workdir, details, device, options, progress, cancel)
        check_cancel(cancel)
        for index, stem in enumerate(result.stems):
            target = out_dir / stem.path.name
            os.replace(stem.path, target)
            leftovers.append(target)
            result.stems[index] = replace(stem, path=target)
        leftovers = [workdir]
        if progress is not None:
            progress(ProgressEvent(1.0, "finalize", "Tamamlandı"))
        return result
    except BaseException as error:
        release_frames(error)
        raise
    finally:
        remove(leftovers)


def _separate(
    backend: Backend,
    input_path: Path,
    workdir: Path,
    details: audio.SourceDetails,
    device: str,
    options: SeparationOptions,
    progress: ProgressCallback | None,
    cancel: threading.Event | None,
) -> SeparationResult:
    started = time.monotonic()
    info = details.info
    out_dir = workdir / "stems"
    out_dir.mkdir()
    preset = PRESETS[options.preset]

    splits = _wanted_splits(options)
    io_cost = 0.5 + 0.02 * info.duration
    total_cost = (
        2 * io_cost
        + sum(_pass_cost(p, info.duration) for p in preset.passes)
        + sum(_pass_cost(s.step, info.duration) for s in splits)
    )
    tracker = _Progress(progress, total_cost)
    warnings: list[str] = []

    written: list[StemFile] = []
    check_cancel(cancel)
    tracker.begin("decode", "Dosya okunuyor…", io_cost)
    source, decode_warnings = audio.decode(input_path, details, workdir, cancel)
    warnings += decode_warnings
    frames = source.shape[0]
    rate = info.sample_rate
    info = replace(info, duration=frames / rate)
    if info.channels > 2:
        warnings.append(
            f"Kaynak {info.channels} kanallı; stereoya indirilerek işlendi. "
            "Kanalların toplamı stereo indirgemeye eşittir."
        )
    if details.audio_streams > 1:
        warnings.append(
            f"Dosyada {details.audio_streams} ses akışı var; yalnızca birincisi işlendi."
        )
    meter = audio.Meter(rate)
    for block in audio.blocks(source):
        check_cancel(cancel)
        meter.add(block)
    reference_db = meter.loudest_db
    mix = _to_model_rate(source, rate, workdir, cancel)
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

    if any(split.parent == MAIN_STEMS[-1] for split in splits):
        _add_remainder(estimates, mix, workdir)
    # Boş üst kanal için model çalıştırılmaz; payı hemen düşülür ki kalan süre doğru görünsün.
    skipped = [
        s for s in splits if by_name[s.parent].silent and (options.auto_split or s.shared)
    ]  # fmt: skip
    for split in skipped:
        tracker.skip(_pass_cost(split.step, seconds))
    done: list[Split] = []
    for split in splits:
        if split in skipped:
            continue
        check_cancel(cancel)
        tracker.begin(split.stage, split.message, _pass_cost(split.step, seconds))
        stems = _run_split(
            job, split, by_name[split.parent], estimates[split.parent], source.shape, rate,
            out_dir, reference_db, options.auto_split,
        )  # fmt: skip
        written += stems
        if not by_name[split.parent].silent:
            done.append(split)

    check_cancel(cancel)
    error_db = _reconstruction_error_db(main, source)
    used = [] if silent_source else [MODELS[p.model].filename for p in preset.passes]
    used += [MODELS[s.step.model].filename for s in done]
    warnings += [
        f"{name}: model bu kanalın bir bölümünde geçersiz değer üretti; o bölüm sıfırlandı ve "
        "sesi artık kanalda kaldı."
        for name in (*MAIN_STEMS, *SUBSTEM_PARENTS)
        if name in job.invalid
    ]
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
