"""İş kuyruğu: tek çalışan iş parçacığı, kalıcı kayıt ve canlı durum yayını."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stemlab.types import (
    AudioInfo,
    Engine,
    JobCancelled,
    ProgressEvent,
    SeparationOptions,
    SeparationResult,
)

from .previews import (
    SOURCE_PREVIEW,
    STORED_POINTS,
    build_previews,
    clean_peaks,
    load_peaks,
    reduce_peaks,
    source_peaks,
)
from .schemas import (
    FALLBACK_COLOR,
    STEM_COLORS,
    STEM_LABELS,
    TERMINAL,
    Job,
    JobOptions,
    ResultOut,
    SourceOut,
    StemOut,
    StoredJob,
    finite,
    with_stem_labels,
)
from .storage import STEM_NAME_RE, Storage, safe_base_name

log = logging.getLogger("stemlab.server")

INTERRUPTED = "Sunucu kapandığı için iş yarıda kaldı. Dosyayı yeniden yükleyip tekrar deneyin."
# İlerlemenin son dilimi önizlemelere ayrılır; motorun 0..1 değeri bu paya ölçeklenir.
_ENGINE_SHARE = 0.97


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MissingFileError(Exception):
    """İşin ses dosyası diskte yok (ör. klasör elle temizlenmiş)."""


class JobEntry:
    """Bellekteki iş. Alanlar ``JobManager._lock`` altında değiştirilir."""

    def __init__(self, record: StoredJob) -> None:
        self.record = record
        self.version = 0
        self.cancel = threading.Event()  # motora verilen iptal bayrağı
        self.cancel_requested = False  # iptali kullanıcı istedi (sunucu kapanışı değil)
        self.deleted = False
        self.released = threading.Event()  # iş parçacığı işi bıraktı
        self.subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self.io_lock = threading.Lock()
        self.saved_version = -1
        self.peaks: dict[str, list[float]] | None = None  # diskten ilk istekte okunur

    @property
    def id(self) -> str:
        return self.record.id


class JobManager:
    def __init__(self, engine: Engine, storage: Storage) -> None:
        self.engine = engine
        self.storage = storage
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._jobs: dict[str, JobEntry] = {}
        self._queue: deque[JobEntry] = deque()
        self._current: JobEntry | None = None
        self._stopping = False
        self._last_created_ns = 0
        self._thread: threading.Thread | None = None

    # -- yaşam döngüsü ----------------------------------------------------------
    def start(self) -> None:
        self.storage.open()
        try:
            for record in self.storage.load_records():
                if record.status not in TERMINAL:
                    record.status = "error"
                    record.error = record.message = INTERRUPTED
                    record.finished_at = _now()
                    self.storage.remove_outputs(record.id)
                    try:
                        self.storage.write_record(self.storage.job_dir(record.id), record)
                    except OSError:  # sonraki açılışta yine düzeltilir; sunucuyu durdurmasın
                        log.exception("İş kaydı yazılamadı: %s", record.id)
                self._jobs[record.id] = JobEntry(record)
        except BaseException:
            self.storage.close()
            raise
        self._thread = threading.Thread(target=self._run, name="stemlab-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Çalışan işi keser. Kaydı diskte "running" kalır, sonraki açılışta hata olur."""
        with self._lock:
            self._stopping = True
            if self._current is not None:
                self._current.cancel.set()
            self._wake.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return  # klasör hâlâ kullanımda; kilit süreç bitince kalkar
        self.storage.close()

    # -- sorgular ---------------------------------------------------------------
    def get(self, job_id: str) -> JobEntry | None:
        with self._lock:
            return self._jobs.get(job_id)

    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._current is not None

    def is_separating(self) -> bool:
        """Sırada ya da işlenmekte olan ayırma var mı. ``is_busy``'den farkı: biten işin kaydı
        diske yazılırken de yanlıştır; iş o sırada artık çekirdek kullanmaz."""
        with self._lock:
            current = self._current
            return bool(self._queue) or (
                current is not None and current.record.status not in TERMINAL
            )

    def snapshot(self, entry: JobEntry) -> Job:
        with self._lock:
            position = self._queue.index(entry) + 1 if entry in self._queue else 0
            return entry.record.public(position)

    def list(self) -> list[Job]:
        with self._lock:
            entries = sorted(self._jobs.values(), key=lambda e: e.record.created_ns, reverse=True)
            return [self.snapshot(e) for e in entries]

    def peaks(self, entry: JobEntry, name: str, points: int) -> list[float]:
        """Bitmiş işin dalga biçimi; hazırlanmış veriden, yoksa dosyadan (engelleyici)."""
        if entry.peaks is None:
            entry.peaks = load_peaks(self.storage.peaks_path(entry.id))
        stored = entry.peaks.get(name)
        if stored is None:
            stored = entry.peaks[name] = self._compute_peaks(entry, name, STORED_POINTS)
        if points > len(stored):
            stored = self._compute_peaks(entry, name, points)
        return reduce_peaks(stored, points)

    def _compute_peaks(self, entry: JobEntry, name: str, points: int) -> list[float]:
        if name != SOURCE_PREVIEW:
            path = self.storage.stem_path(entry.id, name)
            if not path.is_file():
                raise MissingFileError
            return clean_peaks(self.engine.peaks(path, points))
        source = self.storage.job_dir(entry.id) / entry.record.source_file
        stem = self.storage.stem_path(entry.id, entry.record.stems[0].name)
        if not (source.is_file() and stem.is_file()):
            raise MissingFileError
        workdir = self.storage.new_tmp("peaks")
        try:
            return source_peaks(source, stem, workdir, points, self.engine.peaks)
        finally:
            self.storage.janitor.discard(workdir)

    # -- işlemler ---------------------------------------------------------------
    def submit(
        self, staged_source: Path, filename: str, info: AudioInfo, options: JobOptions
    ) -> Job:
        """``staged_source`` dosyasının klasörünü iş klasörüne dönüştürüp sıraya koyar."""
        if self._thread is None:
            raise RuntimeError("İş kuyruğu başlatılmadı (uygulama lifespan ile çalıştırılmalı)")
        with self._lock:
            # Windows saati kaba adımlarla ilerler; sıralama için değerler tekil olmalı.
            created_ns = self._last_created_ns = max(time.time_ns(), self._last_created_ns + 1)
        record = StoredJob(
            id=self.storage.new_job_id(),
            filename=filename,
            title=(info.title or "").strip() or safe_base_name(filename),
            message="Sırada bekliyor…",
            created_at=_now(),
            created_ns=created_ns,
            options=options,
            source=SourceOut(
                duration=info.duration,
                sample_rate=info.sample_rate,
                channels=info.channels,
                codec=info.codec,
                bit_depth=info.bit_depth,
            ),
            source_file=staged_source.name,
        )
        self.storage.write_record(staged_source.parent, record)
        self.storage.adopt(staged_source.parent, record.id)
        entry = JobEntry(record)
        with self._lock:
            self._jobs[record.id] = entry
            self._queue.append(entry)
            snapshot = self.snapshot(entry)
            self._wake.notify_all()
        return snapshot

    def cancel(self, entry: JobEntry) -> Job:
        with self._lock:
            self._request_cancel(entry)
        self._save(entry)
        return self.snapshot(entry)

    def _request_cancel(self, entry: JobEntry) -> None:
        """Kilit altında çağrılır. Bitmiş işte etkisizdir."""
        if entry.record.status in TERMINAL:
            return
        entry.cancel_requested = True
        entry.cancel.set()
        if entry in self._queue:
            self._queue.remove(entry)
            self._finish(entry, "cancelled", "İptal edildi.")
            self._touch_queue()
        else:
            entry.record.message = "İptal ediliyor…"
            self._touch(entry)

    def delete(self, entry: JobEntry, timeout: float) -> bool:
        """İşi listeden hemen çıkarır, çalışıyorsa durmasını bekler, sonra dosyaları siler.

        ``timeout`` içinde durmazsa dosyaları iş parçacığı bırakır bırakmaz kendisi siler.
        Kayıt daha önce silinmişse ``False`` döner.
        """
        with self._lock:
            if self._jobs.pop(entry.id, None) is None:
                return False
            entry.deleted = True
            self._request_cancel(entry)
            running = self._current is entry
        self.storage.mark_deleted(entry.id)
        if running:
            entry.released.wait(timeout)
        else:
            self._remove_files(entry)
        return True

    # -- canlı durum --------------------------------------------------------------
    async def events(self, entry: JobEntry, ping_seconds: float) -> AsyncIterator[Job | None]:
        """Her değişiklikte güncel durumu, sessizlikte ``None`` (ping) üretir.

        Aboneye olay değil "değişti" bilgisi iletilir; yavaş istemcide ara durumlar
        birikmez, son durum her zaman gönderilir.
        """
        changed = asyncio.Event()
        subscriber = (asyncio.get_running_loop(), changed)
        with self._lock:
            entry.subscribers.add(subscriber)
        try:
            sent = -1
            while True:
                changed.clear()
                with self._lock:
                    version, job = entry.version, self.snapshot(entry)
                if version != sent:
                    sent = version
                    yield job
                    if job.status in TERMINAL:
                        return
                try:
                    await asyncio.wait_for(changed.wait(), ping_seconds)
                except (TimeoutError, asyncio.TimeoutError):
                    yield None
        finally:
            with self._lock:
                entry.subscribers.discard(subscriber)

    def _touch(self, entry: JobEntry) -> None:
        """Kilit altında çağrılır."""
        entry.version += 1
        for loop, changed in entry.subscribers:
            try:
                loop.call_soon_threadsafe(changed.set)
            except RuntimeError:  # olay döngüsü kapanmış
                pass

    def _touch_queue(self) -> None:
        for entry in self._queue:
            self._touch(entry)

    # -- kayıt --------------------------------------------------------------------
    def _save(self, entry: JobEntry) -> None:
        """Kaydı diske yazar. ``_lock`` tutulurken çağrılmaz (disk beklemesi döngüyü keser)."""
        with entry.io_lock:
            with self._lock:
                version, record = entry.version, entry.record.model_copy(deep=True)
                if entry.deleted or version <= entry.saved_version:
                    return
            try:
                self.storage.write_record(self.storage.job_dir(entry.id), record)
                entry.saved_version = version
            except OSError:
                log.exception("İş kaydı yazılamadı: %s", entry.id)

    def _remove_files(self, entry: JobEntry) -> None:
        with entry.io_lock:
            self.storage.remove_job(entry.id)

    def _finish(self, entry: JobEntry, status: str, message: str, **fields: Any) -> None:
        """Kilit altında çağrılır; işi son durumuna getirir."""
        values = {"status": status, "message": message, "finished_at": _now(), **fields}
        entry.record = entry.record.model_copy(update=values)
        self._touch(entry)

    # -- iş parçacığı ---------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    return
                entry = self._current = self._queue.popleft()
                entry.record.status = "running"
                entry.record.message = "Başlatılıyor…"
                entry.record.started_at = _now()
                self._touch(entry)
                self._touch_queue()
            try:
                self._save(entry)
                self._process(entry)
                self._save(entry)
            except BaseException:  # iş parçacığı hiçbir koşulda ölmemeli
                log.exception("İş sonlandırılırken hata: %s", entry.id)
            finally:
                with self._lock:
                    self._current = None
                    deleted = entry.deleted
                if deleted:
                    self._remove_files(entry)
                entry.released.set()

    def _process(self, entry: JobEntry) -> None:
        try:
            result, stems = self._separate(entry)
            with self._lock:
                if entry.cancel.is_set():
                    raise JobCancelled
                self._finish(
                    entry, "done", "Tamamlandı.", progress=1.0, stage="finalize",
                    stems=stems, result=result,
                )  # fmt: skip
            return
        except JobCancelled:
            if self._stopping and not entry.cancel_requested:
                return  # kayıt "running" kalır; sonraki açılışta hata olarak işaretlenir
            outcome: tuple[str, str, str | None] = ("cancelled", "İptal edildi.", None)
        except BaseException as exc:  # modeller SystemExit dahil her şeyi fırlatabilir
            log.exception("Ayırma başarısız: %s", entry.id)
            error = f"Ayırma başarısız oldu: {str(exc).strip() or type(exc).__name__}"
            outcome = ("error", "Ayırma başarısız oldu.", error)
        self.storage.remove_outputs(entry.id)
        status, message, error_text = outcome
        with self._lock:
            self._finish(entry, status, message, error=error_text)

    def _separate(self, entry: JobEntry) -> tuple[ResultOut, list[StemOut]]:
        job_dir = self.storage.job_dir(entry.id)
        source = job_dir / entry.record.source_file
        stems_dir = job_dir / "stems"
        stems_dir.mkdir(exist_ok=True)
        options = entry.record.options

        def report(fraction: float, stage: str, message: str) -> None:
            with self._lock:
                record = entry.record
                if entry.cancel.is_set():  # "İptal ediliyor…" metni korunur
                    return
                record.progress = max(record.progress, min(1.0, max(0.0, finite(fraction))))
                record.stage, record.message = stage, message
                self._touch(entry)

        def on_progress(event: ProgressEvent) -> None:
            report(event.fraction * _ENGINE_SHARE, event.stage, event.message)

        result = self.engine.separate(
            source,
            stems_dir,
            SeparationOptions(
                preset=options.preset,
                split_drums=options.split_drums,
                split_vocals=options.split_vocals,
                split_other=options.split_other,
                auto_split=options.auto_split,
            ),
            progress=on_progress,
            cancel=entry.cancel,
        )
        paths = self._check_stems(entry, result)

        message = "Önizlemeler hazırlanıyor…"
        report(_ENGINE_SHARE, "finalize", message)
        failures = build_previews(
            source,
            paths,
            job_dir,
            entry.cancel,
            lambda f: report(_ENGINE_SHARE + (1 - _ENGINE_SHARE) * f, "finalize", message),
            self.engine.peaks,
        )
        warnings = [with_stem_labels(w) for w in result.warnings]
        for name in failures:
            label = "Özgün kayıt" if name == SOURCE_PREVIEW else STEM_LABELS.get(name, name)
            warnings.append(f"{label} için dinleme önizlemesi hazırlanamadı.")
        return _describe(result, warnings)

    def _check_stems(self, entry: JobEntry, result: SeparationResult) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for stem in result.stems:
            if not STEM_NAME_RE.fullmatch(stem.name):
                raise RuntimeError(f"geçersiz kanal adı: {stem.name!r}")
            expected = self.storage.stem_path(entry.id, stem.name)
            written = Path(stem.path)
            if not (expected.is_file() and written.is_file() and written.samefile(expected)):
                raise RuntimeError(f"kanal dosyası beklenen yerde değil: {stem.name}")
            paths[stem.name] = expected
        if not paths:
            raise RuntimeError("motor hiç kanal üretmedi")
        return paths


def _describe(result: SeparationResult, warnings: list[str]) -> tuple[ResultOut, list[StemOut]]:
    stems = [
        StemOut(
            name=s.name,
            label=STEM_LABELS.get(s.name, s.name),
            parent=s.parent,
            peak=finite(s.peak),
            rms_db=finite(s.rms_db),
            silent=bool(s.silent),
            color=STEM_COLORS.get(s.name, FALLBACK_COLOR),
        )
        for s in result.stems
    ]
    out = ResultOut(
        device=result.device,
        models=list(result.models),
        elapsed_seconds=float(result.elapsed_seconds),
        reconstruction_error_db=finite(result.reconstruction_error_db),
        warnings=warnings,
    )
    return out, stems
