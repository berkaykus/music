"""``/api/system``: sürüm, klasörler, disk kullanımı ve NVIDIA hızlandırma paketi."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar

from fastapi import APIRouter, HTTPException

from stemlab import __version__, gpu_pack, paths

from .device import DeviceProbe
from .schemas import DiskOut, GpuPackOut, GpuTaskOut, PathsOut, SystemOut

log = logging.getLogger("stemlab.server")

SIZE_TTL = 5.0
GPU_STATUS_TTL = 30.0
_STOP_WAIT = 10.0

T = TypeVar("T")


class Cached(Generic[T]):
    """Pahalı bir değeri saklar. Süresi dolunca eski değeri hemen döndürüp arka planda
    yeniler; böylece sık sorgulayan arayüz hiçbir zaman hesabı beklemez (ilk çağrı hariç)."""

    def __init__(self, compute: Callable[[], T], ttl: float) -> None:
        self._compute = compute
        self._ttl = ttl
        self._lock = threading.Lock()
        self._first = threading.Lock()
        self._value: tuple[T, float] | None = None
        self._generation = 0
        self._refreshing = False

    def get(self) -> T:
        with self._lock:
            if self._value is not None:
                value, expires = self._value
                if time.monotonic() >= expires and not self._refreshing:
                    self._refreshing = True
                    threading.Thread(target=self._refresh, daemon=True).start()
                return value
        with self._first:  # eşzamanlı ilk istekler tek hesabı paylaşır
            with self._lock:
                if self._value is not None:
                    return self._value[0]
            return self._update()

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._value = None

    def _update(self) -> T:
        with self._lock:
            generation = self._generation
        value = self._compute()
        with self._lock:
            if generation == self._generation:
                self._value = (value, time.monotonic() + self._ttl)
        return value

    def _refresh(self) -> None:
        try:
            self._update()
        except Exception:
            log.exception("Sistem bilgisi yenilenemedi")
        finally:
            with self._lock:
                self._refreshing = False


def folder_size(folder: Path) -> int:
    total = 0
    pending = [os.fspath(folder)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:  # o sırada silinen dosya
                        continue
        except OSError:
            continue
    return total


def _pack_status() -> dict[str, Any]:
    try:
        return gpu_pack.status().to_dict()
    except Exception:  # sistem bilgisi paketin durumuna bağlı kalmasın
        log.exception("NVIDIA paketinin durumu okunamadı")
        return {
            "supported": False,
            "nvidia_detected": False,
            "gpu_name": None,
            "installed": False,
            "active": False,
            "needs_restart": False,
            "version": None,
            "download_mb": gpu_pack.DOWNLOAD_MB,
        }


def _free_bytes(folder: Path) -> int:
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return 0


class PackBusyError(Exception):
    pass


class GpuPackTask:
    """Paket kurulumu: aynı anda tek işlem, kendi iş parçacığında, istekten bağımsız."""

    def __init__(self) -> None:
        self.status = Cached(_pack_status, GPU_STATUS_TTL)
        self._lock = threading.Lock()
        self._busy = False
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._cleanup: threading.Thread | None = None
        self._task = GpuTaskOut()

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def snapshot(self) -> GpuTaskOut:
        with self._lock:
            return self._task.model_copy()

    def start_cleanup(self) -> None:
        """Yarım kalmış kurulumu arka planda siler (birkaç GB olabilir)."""
        self._cleanup = threading.Thread(
            target=self._clean, name="stemlab-gpu-cleanup", daemon=True
        )
        self._cleanup.start()

    def _clean(self) -> None:
        try:
            gpu_pack.cleanup_leftovers()
        except Exception:
            log.exception("Yarım kalan NVIDIA paketi temizlenemedi")

    def _acquire(self) -> None:
        """``_lock`` altında çağrılır."""
        if self._busy:
            raise PackBusyError
        self._busy = True

    def _wait_cleanup(self) -> None:
        if self._cleanup is not None:
            self._cleanup.join()

    def install(self) -> None:
        with self._lock:
            self._acquire()
            self._cancel = threading.Event()
            self._task = GpuTaskOut(state="running", message="Kurulum başlatılıyor…")
            self._thread = threading.Thread(
                target=self._run, args=(self._cancel,), name="stemlab-gpu-pack", daemon=True
            )
            self._thread.start()

    def cancel(self) -> None:
        with self._lock:
            if self._task.state == "running":
                self._cancel.set()
                self._task.message = "İptal ediliyor…"

    def remove(self) -> None:
        with self._lock:
            self._acquire()
        try:
            self._wait_cleanup()
            gpu_pack.remove()
        finally:
            self.status.invalidate()
            with self._lock:
                self._busy = False
                self._task = GpuTaskOut()

    def _run(self, cancel: threading.Event) -> None:
        def report(fraction: float, message: str) -> None:
            with self._lock:
                if not cancel.is_set():
                    self._task.progress = max(self._task.progress, min(1.0, float(fraction)))
                    self._task.message = message

        try:
            self._wait_cleanup()
            gpu_pack.install(report, cancel)
            state, message = "done", None
        except gpu_pack.GpuPackCancelled as exc:
            state, message = "cancelled", str(exc)
        except gpu_pack.GpuPackError as exc:
            state, message = "error", str(exc)
        except BaseException:
            log.exception("NVIDIA paketi kurulamadı")
            state, message = (
                "error",
                "NVIDIA hızlandırma paketi beklenmeyen bir hatayla kurulamadı.",
            )
        self.status.invalidate()  # yeni durum, görev bitti görünmeden önce geçerli olsun
        with self._lock:
            self._busy = False
            self._task.state = state
            if state == "done":
                self._task.progress = 1.0
                if cancel.is_set():  # iptal geç kaldı; "İptal ediliyor…" yazısı kalmasın
                    message = "NVIDIA hızlandırma paketi kuruldu."
            if message is not None:
                self._task.message = message

    def stop(self) -> None:
        """Kapanışta indirmeyi keser; pip süreci arkada kalmasın diye kısa süre bekler."""
        with self._lock:
            self._cancel.set()
            thread = self._thread
        if thread is not None:
            thread.join(_STOP_WAIT)


def system_folders(data: Path) -> dict[str, Path]:
    return {"data": data, "models": paths.models_dir(), "logs": paths.user_root() / "logs"}


def build_system_router(
    device: DeviceProbe,
    data: Path,
    jobs: Path,
    task: GpuPackTask,
    desktop: Callable[[], bool],
    show_paths: bool = True,
) -> APIRouter:
    """``show_paths``: klasör yolları kullanıcı adını içerir; çevrimiçi kipte siteye verilmez."""
    router = APIRouter(prefix="/api/system")
    folders = system_folders(data)
    sizes = Cached(lambda: (folder_size(jobs), folder_size(folders["models"])), SIZE_TTL)

    def system() -> SystemOut:
        info = device.state
        jobs_bytes, models_bytes = sizes.get()
        # Görev durumdan önce okunur: "done" görülüyorsa durum da kurulumdan sonrakidir.
        current = task.snapshot()
        pack = task.status.get()
        if not info.ready:
            # torch o an yükleniyor olabilir; CUDA hakkında henüz hüküm verilemez.
            pack = {**pack, "needs_restart": False, "cuda_unavailable": False}
        return SystemOut(
            version=__version__,
            desktop=desktop(),
            device=info.device,
            device_name=info.name,
            backend=info.backend,
            ready=info.ready,
            paths=PathsOut(
                **{name: str(path) if show_paths else "" for name, path in folders.items()}
            ),
            disk=DiskOut(
                jobs_bytes=jobs_bytes,
                models_bytes=models_bytes,
                free_bytes=_free_bytes(data),
            ),
            gpu_pack=GpuPackOut(**pack, task=current),
        )

    @router.get("")
    def get_system() -> SystemOut:
        return system()

    @router.post("/gpu-pack/install", status_code=202)
    def install_pack() -> SystemOut:
        try:
            task.install()
        except PackBusyError:
            raise HTTPException(409, "NVIDIA hızlandırma paketi işlemi zaten sürüyor.") from None
        return system()

    @router.post("/gpu-pack/cancel")
    def cancel_pack() -> SystemOut:
        task.cancel()
        return system()

    @router.post("/gpu-pack/remove")
    def remove_pack() -> SystemOut:
        try:
            task.remove()
        except PackBusyError:
            raise HTTPException(
                409, "Kurulum sürerken paket kaldırılamaz. Önce kurulumu iptal edin."
            ) from None
        return system()

    return router
