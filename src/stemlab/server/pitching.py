"""Kanalların tonunu değiştirme: iş başına ayar, arka planda üretim, dosyaların ömrü.

Bir işin iki ayarı tutulur: ``applied`` (dosyaları hazır, mikserin ve dışa aktarmanın
kullandığı) ve ``requested`` (kullanıcının son istediği). Üretim bitince ikisi eşitlenir;
o âna kadar eski ses çalınmaya devam eder. Kayıt ``job.json``'dan ayrıdır (``pitch.json``);
bu dosyası olmayan iş "değişiklik yok" demektir.

Dosyalar ``pitch/<kanal>.<sürüm>.wav|mp3|json`` adıyla durur. Sürüm yarım tonun yüzde biri
ve formant işaretinden oluşur (``p200``, ``m150f``); özgün kanalın sürümü ``0``'dır. JSON
en son yazılır: o yoksa ya da WAV'ın boyu tutmuyorsa kanal hazır sayılmaz. Diskte yalnızca
``applied``, üretim sürerken bir de ``requested`` için gerekenler tutulur; önceki ayar
saklanmaz (altı kanallı bir işte her ayar, ayrılmış kanallar kadar yer kaplar).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from stemlab import audio
from stemlab.pitch import MAX_SEMITONES, MIN_SEMITONES, shift
from stemlab.types import SUBSTEM_PARENTS, Engine, JobCancelled

from . import fsutil
from .exports import disk_is_full
from .previews import STORED_POINTS, clean_peaks, encode_preview, reduce_peaks
from .schemas import STEM_LABELS, Job, PitchOut, PitchSettings
from .storage import Storage

log = logging.getLogger("stemlab.server")

ORIGINAL = "0"
INTERRUPTED = "Program kapandığı için ton değişikliği yarıda kaldı. Yeniden uygulayın."
_PARTIAL = ".part-"
_CORES = os.cpu_count() or 1
_MAX_PARALLEL = 8
# Aynı anda işlenen kanalların toplam bellek payı. Bir kanal, kayan noktalı boyunun yaklaşık
# 5-7 katını kullanır (4 dakikalık stereo kanalda 390-570 MB ölçüldü).
_MEMORY_BUDGET = 4 * 1024**3
_MEMORY_FACTOR = 7


def in_vocal_family(name: str) -> bool:
    seen: set[str] = set()
    current: str | None = name
    while current is not None and current not in seen:
        if current == "vocals":
            return True
        seen.add(current)
        current = SUBSTEM_PARENTS.get(current)
    return False


def version_of(name: str, settings: PitchSettings) -> str:
    """Kanalın bu ayardaki sürümü; adreste ve dosya adında kullanılır."""
    cents = round(settings.semitones.get(name, 0.0) * 100)
    if cents == 0:
        return ORIGINAL
    formants = settings.preserve_voice and in_vocal_family(name)
    return f"{'p' if cents > 0 else 'm'}{abs(cents)}{'f' if formants else ''}"


def _parse_version(version: str) -> tuple[float, bool]:
    cents = int(version[1:].rstrip("f"))
    return (cents if version[0] == "p" else -cents) / 100, version.endswith("f")


def check_settings(job: Job, settings: PitchSettings) -> PitchSettings:
    """Adları ve sınırları denetler; sıfırları atar, değerleri sente yuvarlar."""
    known = {s.name for s in job.stems}
    unknown = [n for n in settings.semitones if n not in known]
    if unknown:
        names = ", ".join(STEM_LABELS.get(n, n) for n in unknown)
        raise HTTPException(422, f"Bu işte olmayan kanal: {names}")
    for name, value in settings.semitones.items():
        if not MIN_SEMITONES <= value <= MAX_SEMITONES:  # NaN da buraya düşer
            label = STEM_LABELS.get(name, name)
            raise HTTPException(
                422, f"{label}: ton değişikliği -12 ile +12 yarım ton arasında olmalı."
            )
    rounded = {n: round(v, 2) for n, v in settings.semitones.items()}
    return PitchSettings(
        semitones={n: v for n, v in rounded.items() if v}, preserve_voice=settings.preserve_voice
    )


@dataclass(frozen=True)
class ShiftedStem:
    path: Path
    peak: float
    rms_db: float


@dataclass(eq=False)
class _Render:
    """Üretilecek tek kanal dosyası."""

    job_id: str
    name: str
    version: str
    seconds: float  # ses süresi x kanal sayısı; ilerleme tahmini için
    memory: int
    cancel: threading.Event = field(default_factory=threading.Event)
    started: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.name, self.version


@dataclass(eq=False)
class _State:
    """Bir işin ton durumu. Alanları ``PitchManager._lock`` altında değişir."""

    job_id: str
    stems: dict[str, bool]  # ad → boş mu
    applied: PitchSettings = field(default_factory=PitchSettings)
    requested: PitchSettings = field(default_factory=PitchSettings)
    renders: dict[tuple[str, str], _Render] = field(default_factory=dict)
    total: int = 0  # bu uygulamada üretilecek kanal sayısı; 0 = üretim yok
    error: str | None = None
    readers: int = 0

    def versions(self, settings: PitchSettings) -> dict[str, str]:
        """Sesi değişen kanallar. Boş kanalın kaydırılacak sesi yoktur, atlanır."""
        found = {n: version_of(n, settings) for n, silent in self.stems.items() if not silent}
        return {n: v for n, v in found.items() if v != ORIGINAL}


class PitchManager:
    def __init__(
        self, engine: Engine, storage: Storage, separating: Callable[[], bool] = lambda: False
    ) -> None:
        self._engine = engine
        self._storage = storage
        self._separating = separating
        self._lock = threading.RLock()
        self._states: dict[str, _State] = {}
        self._deleted: set[str] = set()
        self._queue: deque[_Render] = deque()
        self._active: set[_Render] = set()
        self._idle = threading.Condition(self._lock)
        self._stopping = False
        # Bir kanal-saniyesini işlemek için gereken süre; her üretimde güncellenir.
        self._pace = 0.08

    # -- yaşam döngüsü ----------------------------------------------------------
    def stop(self, timeout: float = 5.0) -> None:
        """Bekleyenleri iptal eder. Kitaplık çağrısı bölünemez; çalışan kanal en çok
        ``timeout`` beklenir, sonra bitse de sonucu yazılmaz."""
        with self._lock:
            self._stopping = True
            self._queue.clear()
            for render in self._active:
                render.cancel.set()
            self._idle.wait_for(lambda: not self._active, timeout)

    def is_busy(self) -> bool:
        with self._lock:
            return any(not r.cancel.is_set() for r in (*self._active, *self._queue))

    def forget(self, job_id: str) -> None:
        """İş siliniyor: üretimi iptal eder, yenisini engeller. Dosyaları iş klasörüyle gider."""
        with self._lock:
            self._deleted.add(job_id)
            state = self._states.pop(job_id, None)
            if state is not None:
                self._cancel(state, keep=set())

    # -- sorgular ---------------------------------------------------------------
    def status(self, job: Job) -> PitchOut:
        with self._lock:
            return self._describe(self._state(job))

    def version(self, job: Job, name: str) -> str:
        """Kanalın şu an çalınan sürümü."""
        with self._lock:
            state = self._state(job)
            return state.versions(state.applied).get(name, ORIGINAL)

    def resolve(self, job: Job, name: str, asked: str | None) -> str:
        """İstenen sürüm, verilmediyse geçerli olan. Artık (ya da henüz) geçerli olmayan
        kaydırılmış sürüm verilmez: istemci sesi yanlış adla önbelleğe almamalı."""
        current = self.version(job, name)
        if asked is not None and asked not in (ORIGINAL, current):
            raise HTTPException(404, "Kanalın istenen ton sürümü artık yok.")
        return current if asked is None else asked

    def preview_path(self, job_id: str, name: str, version: str) -> Path:
        return self._file(job_id, name, version, "mp3")

    def peaks(self, job_id: str, name: str, version: str, points: int) -> list[float]:
        stored = (self._sidecar(job_id, name, version) or {}).get("peaks") or []
        if points > len(stored):
            path = self._file(job_id, name, version, "wav")
            if not path.is_file():
                raise HTTPException(404, "Ses dosyası diskte bulunamadı.")
            stored = clean_peaks(self._engine.peaks(path, points))
        return reduce_peaks(stored, points)

    @contextlib.contextmanager
    def reading(self, job: Job, shifted: bool = True) -> Iterator[dict[str, ShiftedStem]]:
        """Dışa aktarma boyunca geçerli dosyaları sabit tutar: bu sırada ayar değişse de
        okunan dosyalar silinmez. ``shifted`` yanlışsa özgün kanallar kullanılır."""
        with self._lock:
            state = self._state(job)
            versions = state.versions(state.applied) if shifted else {}
            state.readers += 1
        try:
            found = {}
            for name, version in versions.items():
                info = self._sidecar(job.id, name, version)
                if info is None:
                    label = STEM_LABELS.get(name, name)
                    raise HTTPException(
                        404, f"{label}: tonu değiştirilmiş ses bulunamadı. Tonu yeniden uygulayın."
                    )
                path = self._file(job.id, name, version, "wav")
                found[name] = ShiftedStem(path, info["peak"], info["rms_db"])
            yield found
        finally:
            with self._lock:
                state.readers -= 1
                self._clean(state)

    # -- işlemler ---------------------------------------------------------------
    def apply(self, job: Job, settings: PitchSettings) -> PitchOut:
        """Yeni ayarı ister. Hazır dosyalar ve süren üretimler yeniden kullanılır, artık
        gerekmeyenler iptal edilir. Üretilecek bir şey yoksa ayar hemen geçerli olur."""
        settings = check_settings(job, settings)
        with self._lock:
            state = self._state(job)
            state.requested, state.error = settings, None
            missing = {
                (n, v)
                for n, v in state.versions(settings).items()
                if self._sidecar(job.id, n, v) is None
            }
            self._cancel(state, keep=missing)
            try:
                if missing:
                    self._start(job, state, missing)
                else:
                    self._accept(state)
            except OSError as exc:  # ör. dolu disk: iş "sürüyor" görünümünde kalmasın
                self._abandon(state, "Ton ayarı kaydedilemedi.")
                if isinstance(exc, FileNotFoundError):
                    raise HTTPException(404, "Kanal dosyası diskte bulunamadı.") from exc
                raise
            return self._describe(state)

    def _start(self, job: Job, state: _State, missing: set[tuple[str, str]]) -> None:
        self._folder(job.id).mkdir(exist_ok=True)
        self._save(state)
        state.total = len(missing)
        self._clean(state)
        seconds = job.source.duration * max(1, job.source.channels)
        order = {name: i for i, name in enumerate(state.stems)}  # ana kanallar önce gelir
        for key in sorted(missing - state.renders.keys(), key=lambda k: order[k[0]]):
            size = self._storage.stem_path(job.id, key[0]).stat().st_size
            state.renders[key] = render = _Render(job.id, *key, seconds, size * _MEMORY_FACTOR)
            self._queue.append(render)
        self._pump()

    def cancel(self, job: Job) -> PitchOut:
        """Süren üretimi (ya da yarıda kalmış isteği) bırakır; geçerli ses olduğu gibi kalır."""
        with self._lock:
            state = self._state(job)
            if state.total or state.error:
                self._abandon(state, None)
                state.requested = state.applied
                self._save(state)
            return self._describe(state)

    # -- durum (hepsi kilit altında) --------------------------------------------------
    def _state(self, job: Job) -> _State:
        if job.id in self._deleted:
            raise HTTPException(404, "İş bulunamadı.")
        state = self._states.get(job.id)
        if state is None:
            state = _State(job.id, {s.name: s.silent for s in job.stems})
            self._load(state)
            self._states[job.id] = state
        return state

    def _load(self, state: _State) -> None:
        """İlk erişimde diskten okur; yarıda kalmış üretimin artıklarını siler."""
        try:
            raw = json.loads(self._record(state.job_id).read_text("utf-8"))
            state.applied = PitchSettings.model_validate(raw["applied"])
            state.requested = PitchSettings.model_validate(raw["requested"])
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ton ayarı okunamadı, yok sayıldı: %s (%s)", state.job_id, exc)
            state.applied, state.requested = PitchSettings(), PitchSettings()
        ready = state.versions(state.applied).items()
        if any(self._sidecar(state.job_id, n, v) is None for n, v in ready):
            state.applied = PitchSettings(preserve_voice=state.applied.preserve_voice)
        if state.applied != state.requested:
            state.error = INTERRUPTED
        self._clean(state)

    def _describe(self, state: _State) -> PitchOut:
        rendering = state.total > 0
        done = state.total - len(state.renders)
        message = state.error or ""
        progress = 1.0
        if rendering:
            now = time.monotonic()
            partial = sum(
                min(0.95, (now - r.started) / max(0.1, r.seconds * self._pace))
                for r in state.renders.values()
                if r.started is not None
            )
            progress = (done + partial) / state.total
            message = f"Ton değiştiriliyor: {done}/{state.total} kanal hazır"
        return PitchOut(
            state="rendering" if rendering else "error" if state.error else "idle",
            progress=progress,
            message=message,
            applied=state.applied,
            requested=state.requested,
            versions=state.versions(state.applied),
        )

    def _accept(self, state: _State) -> None:
        """İstenen ayarın bütün dosyaları hazır."""
        state.applied, state.total = state.requested, 0
        self._save(state)
        self._clean(state)

    def _abandon(self, state: _State, error: str | None) -> None:
        self._cancel(state, keep=set())
        state.total, state.error = 0, error
        self._clean(state)

    def _cancel(self, state: _State, keep: set[tuple[str, str]]) -> None:
        for key, render in list(state.renders.items()):
            if key not in keep:
                render.cancel.set()
                del state.renders[key]
                if render in self._queue:
                    self._queue.remove(render)

    # -- üretim -----------------------------------------------------------------------
    def _limit(self) -> int:
        """Bir çekirdek arayüze ve oynatmaya kalır. Ayırma işi sürerken çekirdeklerin en
        çok dörtte biri kullanılır; ayırma başlayınca çalışan kanallar tamamlanır,
        yenileri bu sınırla başlar."""
        if self._separating():
            return max(1, _CORES // 4)
        return min(_MAX_PARALLEL, max(1, _CORES - 1))

    def _pump(self) -> None:
        """Kilit altında çağrılır; sınırlar izin verdikçe sıradaki kanalları başlatır."""
        while self._queue and not self._stopping and len(self._active) < self._limit():
            used = sum(r.memory for r in self._active)
            if self._active and used + self._queue[0].memory > _MEMORY_BUDGET:
                return
            render = self._queue.popleft()
            render.started = time.monotonic()
            self._active.add(render)
            threading.Thread(
                target=self._run, args=(render,), name="stemlab-pitch", daemon=True
            ).start()

    def _run(self, render: _Render) -> None:
        error: BaseException | None = None
        try:
            self._produce(render)
        except JobCancelled:
            pass
        except BaseException as exc:  # noqa: BLE001 - iş parçacığında kaybolmasın
            error = exc
        with self._lock:
            self._active.discard(render)
            state = self._states.get(render.job_id)
            if state is not None and state.renders.get(render.key) is render:
                self._settle(state, render, error)
            elif state is not None:
                self._clean(state)
            self._idle.notify_all()
            self._pump()

    def _settle(self, state: _State, render: _Render, error: BaseException | None) -> None:
        """Kilit altında: biten kanalı sayar, sonuncusuysa ayarı geçerli kılar."""
        try:
            if self._stopping:
                return  # kayıtta istenen ayar farklı kalır; sonraki açılışta bildirilir
            if error is not None:
                log.error("Ton değiştirilemedi: %s/%s", state.job_id, render.name, exc_info=error)
                self._abandon(state, self._explain(render, error))
                return
            del state.renders[render.key]
            if not state.renders:
                self._accept(state)
        except OSError as exc:
            log.exception("Ton ayarı kaydedilemedi: %s", state.job_id)
            self._abandon(state, self._explain(render, exc))

    def _explain(self, render: _Render, error: BaseException) -> str:
        if disk_is_full(error, self._storage.root):
            return "Diskte yer kalmadığı için ton değiştirilemedi."
        label = STEM_LABELS.get(render.name, render.name)
        return f"Ton değiştirilemedi ({label}): {str(error).strip() or type(error).__name__}"

    def _produce(self, render: _Render) -> None:
        source = self._storage.stem_path(render.job_id, render.name)
        partial = self._folder(render.job_id) / f"{_PARTIAL}{uuid.uuid4().hex[:12]}"
        wav, mp3 = partial.with_suffix(".wav"), partial.with_suffix(".mp3")
        semitones, formants = _parse_version(render.version)

        def check() -> None:
            if render.cancel.is_set():
                raise JobCancelled

        try:
            check()
            data, rate = sf.read(str(source), dtype="float32", always_2d=True)
            check()
            shifted = shift(data, rate, semitones, formants)
            frames, channels = data.shape
            del data
            check()
            meter = audio.write_float_wav(wav, _blocks(shifted, check), rate, channels, frames)
            del shifted
            encode_preview(wav, mp3, frames, rate, channels, render.cancel)
            info = {
                "bytes": wav.stat().st_size,
                "peak": meter.peak,
                "rms_db": meter.rms_db,
                "peaks": clean_peaks(self._engine.peaks(wav, STORED_POINTS)),
            }
            with self._lock:  # iptal ile dosyanın görünür olması birbirini dışlar
                check()
                target = self._file(render.job_id, render.name, render.version, "wav")
                fsutil.replace(wav, target)
                fsutil.replace(mp3, target.with_suffix(".mp3"))
                self._write_json(target.with_suffix(".json"), info)
                if render.started is not None and render.seconds > 5:
                    pace = (time.monotonic() - render.started) / render.seconds
                    self._pace += 0.5 * (pace - self._pace)
        except FileNotFoundError:
            check()  # iş silinirken klasör taşınmıştır
            raise
        finally:
            for path in (wav, mp3):
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)

    # -- dosyalar -------------------------------------------------------------------
    def _record(self, job_id: str) -> Path:
        return self._storage.job_dir(job_id) / "pitch.json"

    def _folder(self, job_id: str) -> Path:
        return self._storage.job_dir(job_id) / "pitch"

    def _file(self, job_id: str, name: str, version: str, extension: str) -> Path:
        return self._folder(job_id) / f"{name}.{version}.{extension}"

    def _sidecar(self, job_id: str, name: str, version: str) -> dict | None:
        """Hazır dosyanın bilgileri; dosyalardan biri eksik ya da yarımsa ``None``."""
        try:
            info = json.loads(self._file(job_id, name, version, "json").read_text("utf-8"))
            whole = self._file(job_id, name, version, "wav").stat().st_size == info["bytes"]
            whole = whole and self._file(job_id, name, version, "mp3").is_file()
            return info if whole else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _save(self, state: _State) -> None:
        record = {
            "applied": state.applied.model_dump(),
            "requested": state.requested.model_dump(),
        }
        self._write_json(self._record(state.job_id), record)

    @staticmethod
    def _write_json(path: Path, content: dict) -> None:
        partial = path.with_name(f"{path.name}.tmp")
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump(content, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        fsutil.replace(partial, path)

    def _clean(self, state: _State) -> None:
        """Kilit altında: gerekmeyen dosyaları siler. Kullanımda olan dosya yerinde kalır,
        sonraki çağrıda yeniden denenir."""
        if state.readers or state.job_id in self._deleted:
            return
        wanted = set(state.versions(state.applied).items())
        if state.total:
            wanted |= set(state.versions(state.requested).items())
        keep = {f"{name}.{version}" for name, version in wanted}
        # Süren (iptal edilmiş olsa da) üretim kendi geçici dosyalarını kendisi siler.
        producing = any(r.job_id == state.job_id for r in self._active)
        try:
            files = sorted(self._folder(state.job_id).iterdir(), key=lambda p: p.suffix != ".json")
        except OSError:
            return
        for path in files:
            if path.name.startswith(_PARTIAL):
                if producing:
                    continue
            elif path.name.removesuffix(".tmp").rpartition(".")[0] in keep:
                continue
            with contextlib.suppress(OSError):
                path.unlink()


def _blocks(data: np.ndarray, check: Callable[[], None]) -> Iterator[np.ndarray]:
    for block in audio.blocks(data):
        check()
        yield block
