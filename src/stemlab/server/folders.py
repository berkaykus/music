"""Masaüstü kipi: klasör seçme, klasör açma ve kullanıcının klasörüne dışa aktarma."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from fastapi import HTTPException

from stemlab.types import DesktopBridge, Engine

from . import fsutil
from .exports import disk_is_full, prepare_export, write_export
from .schemas import FolderExportOut, FolderExportRequest, Job
from .storage import Storage

log = logging.getLogger("stemlab.server")

T = TypeVar("T")


async def run_detached(action: Callable[[], T]) -> T:
    """Dakikalarca sürebilen bir çağrıyı kendi iş parçacığında çalıştırır.

    Ortak havuz kullanılmaz: açık kalan bir pencere ne diğer isteklerin sırasını tutar
    ne de uygulamanın kapanmasını engeller.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()

    def deliver(result: T | None, error: BaseException | None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)  # type: ignore[arg-type]

    def run() -> None:
        result, error = None, None
        try:
            result = action()
        except Exception as exc:  # noqa: BLE001 - bekleyen isteğe aktarılır
            error = exc
        with contextlib.suppress(RuntimeError):  # bu arada sunucu kapandı
            loop.call_soon_threadsafe(deliver, result, error)

    threading.Thread(target=run, name="stemlab-dialog", daemon=True).start()
    return await future


def _key(path: str) -> str:
    # Diske dokunmadan karşılaştırılır; istemciden gelen bir ağ yolunu sorgulamak bile
    # Windows'ta o sunucuya bağlanmaya yol açar.
    return os.path.normcase(os.path.normpath(path))


class DesktopFolders:
    def __init__(self, bridge: DesktopBridge) -> None:
        self._bridge = bridge
        self._lock = threading.Lock()
        self._dialog = threading.Lock()
        self._picked: dict[str, Path] = {}
        self._last: Path | None = None

    async def pick(self) -> Path | None:
        if not self._dialog.acquire(blocking=False):
            raise HTTPException(409, "Klasör seçme penceresi zaten açık.")

        def ask() -> Path | None:
            try:
                chosen = self._bridge.pick_folder(self._last)
                if chosen is None:
                    return None
                folder = Path(os.path.abspath(chosen))
                with self._lock:
                    self._picked[_key(str(folder))] = folder
                    self._last = folder
                return folder
            finally:
                self._dialog.release()

        try:
            return await run_detached(ask)
        except Exception as exc:
            log.exception("Klasör seçme penceresi açılamadı")
            raise HTTPException(500, "Klasör seçme penceresi açılamadı.") from exc

    def require_picked(self, folder: str) -> Path:
        with self._lock:
            known = self._picked.get(_key(folder))
        if known is None:
            raise HTTPException(403, "Bu klasör bu oturumda seçilmedi. Önce klasörü seçin.")
        return known

    def open(self, path: Path) -> None:
        if not path.is_dir():
            raise HTTPException(404, f"Klasör bulunamadı: {path}")
        try:
            self._bridge.open_folder(path)
        except Exception as exc:
            log.exception("Klasör açılamadı: %s", path)
            raise HTTPException(500, "Klasör açılamadı.") from exc


def _place(source: Path, folder: Path) -> Path:
    """Bitmiş dosyayı klasöre taşır; var olan dosyanın üzerine hiçbir koşulda yazmaz."""
    for number in range(1, 10_000):
        suffix = "" if number == 1 else f" ({number})"
        target = folder / f"{source.stem}{suffix}{source.suffix}"
        try:
            if os.name == "nt":  # hedef varsa Windows yeniden adlandırmayı reddeder
                fsutil.retry_locked(lambda t=target: os.rename(source, t), patience=5.0)
                return target
            # POSIX var olan hedefi sessizce değiştirir; ad önce boş dosyayla ayrılır.
            os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        except FileExistsError:
            continue
        try:
            os.replace(source, target)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        return target
    raise FileExistsError(errno.EEXIST, "uygun dosya adı bulunamadı", str(folder))


def _folder_error(exc: BaseException, folder: Path, workdir: Path) -> HTTPException | None:
    """Hatanın nedeni klasörse kullanıcıya anlatan yanıt."""
    if not folder.is_dir():
        return HTTPException(404, f"Klasör bulunamadı: {folder}")
    if disk_is_full(exc, folder):
        return HTTPException(507, "Seçilen klasörün bulunduğu diskte yeterli yer yok.")
    readonly = isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
    # Windows'un "denetimli klasör erişimi" engeli de var olan klasörde "bulunamadı" der.
    blocked = isinstance(exc, FileNotFoundError) and not workdir.is_dir()
    if readonly or blocked:
        return HTTPException(403, "Bu klasöre yazma izni yok. Başka bir klasör seçin.")
    return None


def export_to_folder(
    engine: Engine, storage: Storage, job: Job, folder: Path, request: FolderExportRequest
) -> FolderExportOut:
    """Engelleyici. Dosyalar hedefin içindeki geçici klasörde yazılır, bitince taşınır."""
    if not folder.is_dir():
        raise HTTPException(404, f"Klasör bulunamadı: {folder}")
    files, options = prepare_export(storage, job, request)
    workdir = folder / f".stemlab-{uuid.uuid4().hex[:8]}.tmp"
    placed: list[Path] = []
    try:
        workdir.mkdir()
        outputs, warnings = write_export(engine, files, workdir, options)
        for output in outputs:
            placed.append(_place(output, folder))
    except BaseException as exc:
        # Neden, geçici dosyalar silinmeden saptanır (dolu disk silince boşalır).
        reason = _folder_error(exc, folder, workdir)
        for path in placed:
            storage.janitor.discard(path)
        if isinstance(exc, ValueError):
            raise HTTPException(422, f"Dışa aktarma seçenekleri uygun değil: {exc}") from exc
        if not isinstance(exc, Exception):
            raise
        log.exception("Klasöre dışa aktarma başarısız: %s", job.id)
        raise reason or HTTPException(500, "Dosyalar klasöre yazılamadı.") from exc
    finally:
        storage.janitor.discard(workdir, patience=1.0)
    return FolderExportOut(folder=str(folder), files=[p.name for p in placed], warnings=warnings)
