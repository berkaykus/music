"""Windows'ta da güvenli dosya işlemleri.

Windows'ta açık bir dosya silinemez, taşınamaz ve üzerine yazılamaz; dosyayı açan
biz (süren bir indirme, ffmpeg) ya da virüs tarayıcısı / dizinleyici olabilir. Bu
yüzden yer değiştirme kısa süre yeniden denenir, silinemeyen klasör ise arka planda
silinmek üzere bekletilir.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("stemlab.server")

# Bu dosyayı içeren klasör silinmiş sayılır. Silme yarıda kalırsa klasör yeniden
# iş gibi okunmasın diye her zaman en son silinir.
DELETED_MARKER = ".deleted"

_RETRY_STEP = 0.05


def retry_locked(action: Callable[[], None], patience: float) -> None:
    """``PermissionError`` sürdükçe ``patience`` saniye boyunca yeniden dener."""
    deadline = time.monotonic() + patience
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(_RETRY_STEP)


def replace(src: Path, dst: Path, patience: float = 3.0) -> None:
    retry_locked(lambda: os.replace(src, dst), patience)


def _remove_once(path: Path) -> bool:
    """Silinebilen her şeyi siler; kilitli dosyada durmaz. Hiçbir şey kalmadıysa ``True``."""
    try:
        if not path.is_dir() or path.is_symlink():
            os.unlink(path)
            return True
        with os.scandir(path) as entries:
            names = sorted((e.name for e in entries), key=lambda n: n == DELETED_MARKER)
        complete = True
        for name in names:
            if name == DELETED_MARKER and not complete:
                return False
            complete = _remove_once(path / name) and complete
        if complete:
            os.rmdir(path)
        return complete
    except FileNotFoundError:
        return True
    except OSError:
        return False


class Janitor:
    """Klasörleri siler; o an silinemeyenleri arka planda yeniden dener."""

    def __init__(self, interval: float = 1.0) -> None:
        self._interval = interval
        self._lock = threading.Lock()
        self._pending: set[Path] = set()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def discard(self, path: Path, patience: float = 0.0) -> bool:
        """Yolu siler. ``patience`` içinde silinemezse arka plana bırakıp ``False`` döner."""
        deadline = time.monotonic() + patience
        while not _remove_once(path):
            if time.monotonic() >= deadline:
                self._defer(path)
                return False
            time.sleep(_RETRY_STEP)
        return True

    def _defer(self, path: Path) -> None:
        log.info("Dosya kullanımda, silme ertelendi: %s", path)
        with self._lock:
            self._pending.add(path)
            if self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(
                    target=self._run, name="stemlab-janitor", daemon=True
                )
                self._thread.start()

    def _sweep(self) -> bool:
        with self._lock:
            paths = list(self._pending)
        removed = {p for p in paths if _remove_once(p)}
        with self._lock:
            self._pending -= removed
            if not self._pending:
                self._thread = None
                return True
        return False

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            if self._sweep():
                return

    def close(self) -> None:
        """Son bir kez dener. Kalanları sonraki açılıştaki temizlik siler."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join()
        self._sweep()
