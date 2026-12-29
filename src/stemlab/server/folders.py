"""Masaüstü kipi: klasör seçme, klasör açma ve kullanıcının klasörüne dışa aktarma."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TypeVar

from fastapi import HTTPException

from stemlab.types import DesktopBridge, Engine

from . import fsutil
from .exports import disk_is_full, os_errors, prepare_export, write_export
from .pitching import ShiftedStem
from .schemas import STEM_LABELS, FolderExportOut, FolderExportRequest, Job
from .storage import Storage

log = logging.getLogger("stemlab.server")

T = TypeVar("T")

_WORKDIR_RE = re.compile(r"\.stemlab-[0-9a-f]{8}\.tmp")
_STALE_SECONDS = 3600
_WINDOWS_MAX_PATH = 260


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
        self._exports = 0

    @property
    def available(self) -> bool:
        """Kullanılabilir bir yerel pencere var mı (tarayıcıya düşüldüyse yoktur)."""
        return bool(getattr(self._bridge, "available", True))

    def require_window(self) -> None:
        if not self.available:
            raise HTTPException(404, "Bu işlem yalnızca masaüstü penceresinde kullanılabilir.")

    def is_exporting(self) -> bool:
        with self._lock:
            return self._exports > 0

    @contextlib.contextmanager
    def exporting(self) -> Iterator[None]:
        with self._lock:
            self._exports += 1
        try:
            yield
        finally:
            with self._lock:
                self._exports -= 1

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


def _path_is_invalid(exc: BaseException, longest: Path) -> bool:
    for error in os_errors(exc):
        if error.errno == errno.ENAMETOOLONG or getattr(error, "winerror", None) in (3, 123, 206):
            return True
    # libsndfile ve ffmpeg uzun yolu kendi hatalarıyla bildirir. Windows'ta uzun yol desteği
    # açık olabildiği için uzunluğa yalnızca hata oluştuktan sonra bakılır.
    return (
        os.name == "nt" and not isinstance(exc, OSError) and len(str(longest)) >= _WINDOWS_MAX_PATH
    )


def _folder_error(
    exc: BaseException, folder: Path, workdir: Path, base_name: str
) -> HTTPException | None:
    """Hatanın nedeni klasörse kullanıcıya anlatan yanıt."""
    if not folder.is_dir():
        return HTTPException(404, f"Klasör bulunamadı: {folder}")
    if disk_is_full(exc, folder):
        return HTTPException(507, "Seçilen klasörün bulunduğu diskte yeterli yer yok.")
    longest = f"{base_name} - {max(STEM_LABELS, key=len)}.flac"
    if _path_is_invalid(exc, workdir / ".export-00000000" / longest):
        return HTTPException(
            422,
            "Dosya yolu Windows'un izin verdiğinden uzun ya da ad bu klasörde kullanılamıyor. "
            "Yolu daha kısa bir klasör seçin.",
        )
    readonly = isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
    # Windows'un "denetimli klasör erişimi" engeli de var olan klasörde "bulunamadı" der.
    blocked = isinstance(exc, FileNotFoundError) and not workdir.is_dir()
    if readonly or blocked:
        return HTTPException(403, "Bu klasöre yazma izni yok. Başka bir klasör seçin.")
    return None


def _remove_stale_workdirs(folder: Path, storage: Storage) -> None:
    """Zorla kapatılmış bir aktarımın bıraktığı geçici klasörleri siler."""
    is_junction = getattr(os.path, "isjunction", lambda _: False)
    limit = time.time() - _STALE_SECONDS
    try:
        with os.scandir(folder) as entries:
            found = [
                Path(e.path)
                for e in entries
                if _WORKDIR_RE.fullmatch(e.name)
                and e.is_dir(follow_symlinks=False)
                and not is_junction(e.path)
            ]
        for path in found:
            # Uzun süren bir aktarımın klasörü eski, içindeki dosya yeni olabilir.
            newest = max(p.stat().st_mtime for p in (path, *path.rglob("*")))
            if newest < limit:
                storage.janitor.discard(path)
    except OSError:
        log.warning("Eski geçici klasörler denetlenemedi: %s", folder, exc_info=True)


def export_to_folder(
    engine: Engine,
    storage: Storage,
    job: Job,
    folder: Path,
    request: FolderExportRequest,
    shifted: Mapping[str, ShiftedStem],
) -> FolderExportOut:
    """Engelleyici. Seçilen kanalları klasöre yazar."""
    if not folder.is_dir():
        raise HTTPException(404, f"Klasör bulunamadı: {folder}")
    files, options = prepare_export(storage, job, request, shifted)
    return write_to_folder(
        storage, folder, options.base_name, lambda work: write_export(engine, files, work, options)
    )


def write_to_folder(
    storage: Storage,
    folder: Path,
    base_name: str,
    produce: Callable[[Path], tuple[list[Path], list[str]]],
) -> FolderExportOut:
    """``produce`` dosyaları hedefin içindeki geçici klasöre yazar; bitince taşınırlar."""
    if not folder.is_dir():
        raise HTTPException(404, f"Klasör bulunamadı: {folder}")
    _remove_stale_workdirs(folder, storage)
    workdir = folder / f".stemlab-{uuid.uuid4().hex[:8]}.tmp"
    placed: list[Path] = []
    try:
        workdir.mkdir()
        outputs, warnings = produce(workdir)
        for output in outputs:
            placed.append(_place(output, folder))
    except BaseException as exc:
        # Neden, geçici dosyalar silinmeden saptanır (dolu disk silince boşalır).
        reason = _folder_error(exc, folder, workdir, base_name)
        for path in placed:
            storage.janitor.discard(path)
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, ValueError):
            raise HTTPException(422, f"Dışa aktarma seçenekleri uygun değil: {exc}") from exc
        if not isinstance(exc, Exception):
            raise
        log.exception("Klasöre dışa aktarma başarısız: %s", folder)
        raise reason or HTTPException(500, "Dosyalar klasöre yazılamadı.") from exc
    finally:
        storage.janitor.discard(workdir, patience=1.0)
    return FolderExportOut(folder=str(folder), files=[p.name for p in placed], warnings=warnings)
