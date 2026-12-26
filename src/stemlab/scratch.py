"""Diskte tutulan geçici diziler ve bunların güvenle silinmesi.

Windows, açık ya da belleğe eşlenmiş bir dosyanın silinmesine izin vermez. NumPy eşlemeyi
ancak ona bakan son dizi yok olunca kapatır; bu yüzden silmeden önce başvuruların bırakılmış
olması gerekir. ``release_frames`` bir hatanın iz kaydında tutulan yerel değişkenleri bırakır.
"""

from __future__ import annotations

import errno
import gc
import logging
import os
import shutil
import tempfile
import time
import traceback
import weakref
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Hâlâ açık eşlemeler; testler silme anında boş olduğunu doğrular.
live_maps: weakref.WeakSet = weakref.WeakSet()


class DiskSpaceError(OSError):
    """Diskte yer kalmadı; ``errno`` ENOSPC'dir, iletisi kullanıcıya gösterilebilir."""

    def __init__(self, message: str) -> None:
        super().__init__(errno.ENOSPC, message)

    def __str__(self) -> str:
        return str(self.strerror)


def map_file(path: Path, shape: tuple[int, ...], dtype: type, mode: str) -> np.ndarray:
    array = np.memmap(path, dtype=dtype, mode=mode, shape=shape)
    live_maps.add(array._mmap)
    return array


def scratch_array(workdir: Path, shape: tuple[int, ...], dtype: type = np.float32) -> np.ndarray:
    """Sıfırla dolu dizi; dosyası ``workdir`` içindedir ve onunla birlikte silinir."""
    if 0 in shape:
        return np.zeros(shape, dtype=dtype)
    handle, name = tempfile.mkstemp(dir=workdir, suffix=".tmp")
    os.close(handle)
    return map_file(Path(name), shape, dtype, "w+")


def release_frames(error: BaseException) -> None:
    """Hatanın (ve onu doğuran hataların) iz kaydındaki yerel değişkenleri bırakır."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


def remove(paths: list[Path]) -> None:
    """Dosya ve klasörleri siler. Windows'ta virüs tarayıcı gibi başka bir süreç dosyayı
    kısa süre açık tutabilir; birkaç kez denenir, yine olmazsa yalnızca günlüğe yazılır."""
    gc.collect()
    for path in paths:
        for attempt in range(5):
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
                break
            except FileNotFoundError:
                break
            except OSError as exc:
                if attempt == 4:
                    log.warning("Geçici dosya silinemedi: %s (%s)", path, exc)
                else:
                    time.sleep(0.1 * 2**attempt)
