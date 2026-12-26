"""Veri klasörü düzeni ve disk işlemleri.

``data/jobs/<id>/``  işler; ``data/tmp/``  yarım yüklemeler, dışa aktarma ve silme
artıkları (her açılışta boşaltılır); ``data/.lock``  aynı klasörü iki sunucunun
birden kullanmasını önler.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import tempfile
import time
import unicodedata
import uuid
from pathlib import Path

from . import fsutil
from .fsutil import DELETED_MARKER
from .schemas import StoredJob

log = logging.getLogger("stemlab.server")

JOB_ID_RE = re.compile(r"[0-9a-f]{12}")
STEM_NAME_RE = re.compile(r"[a-z0-9_]{1,40}")

_FORBIDDEN = re.compile(r'[<>:"/\\|?*]')
# Windows bu adları uzantı eklense de aygıt sayar ("CON.wav", "nul.tar.gz").
_RESERVED = re.compile(r"(?i)(con|prn|aux|nul|conin\$|conout\$|(com|lpt)[0-9¹²³])\s*(\.|$)")
_MAX_STEM = 80  # Windows'un 260 karakterlik yol sınırına klasörler ve kanal adı için pay
_CONTENDED = {errno.EACCES, errno.EAGAIN, errno.EDEADLK, getattr(errno, "EDEADLOCK", -1)}


def _split_name(raw: str) -> tuple[str, str]:
    """Yol bilgisini atar, adı Windows dahil her sistemde geçerli kılar: (gövde, uzantı)."""
    name = unicodedata.normalize("NFC", re.split(r"[\\/]", raw)[-1])
    name = "".join(c if c.isprintable() else " " if c.isspace() else "" for c in name)
    path = Path(_FORBIDDEN.sub("_", name).strip(" ."))
    extension = path.suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", path.suffix) else ""
    stem = path.name[: len(path.name) - len(extension)][:_MAX_STEM].strip(" .")
    if _RESERVED.match(stem):
        stem = f"_{stem}"
    return stem, extension


def safe_filename(raw: str) -> str:
    """İstemcinin verdiği adın gösterilecek, dosya adı olarak da geçerli hâli."""
    stem, extension = _split_name(raw)
    return f"{stem or 'ses'}{extension}"


def safe_base_name(filename: str) -> str:
    """Dışa aktarılan dosyaların ön eki."""
    return _split_name(filename)[0] or "track"


def safe_extension(filename: str) -> str:
    return _split_name(filename)[1].lower() or ".bin"


class Storage:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir.resolve()
        self.jobs = self.root / "jobs"
        self.tmp = self.root / "tmp"
        self.janitor = fsutil.Janitor()
        self._lock_fd: int | None = None

    # -- açılış / kapanış ---------------------------------------------------
    def open(self) -> None:
        self.jobs.mkdir(parents=True, exist_ok=True)
        self._acquire_lock()
        self.janitor = fsutil.Janitor()
        self.tmp.mkdir(exist_ok=True)
        for leftover in list(self.tmp.iterdir()):  # klasörün kendisi kalır: kilitli artık olabilir
            self.janitor.discard(leftover)

    def close(self) -> None:
        self.janitor.close()
        if self._lock_fd is not None:
            fd, self._lock_fd = self._lock_fd, None
            try:
                if os.name == "nt":
                    import msvcrt

                    # Kilit dosya konumuna göredir; açarken kilitlenen bayta dönülür.
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)

    def _acquire_lock(self, patience: float = 1.0) -> None:
        """Kısa süre bekler: Windows, sonlanan sürecin kilidini gecikmeyle bırakabilir."""
        fd = os.open(self.root / ".lock", os.O_RDWR | os.O_CREAT)
        deadline = time.monotonic() + patience
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_fd = fd
                return
            except OSError as exc:
                if exc.errno in _CONTENDED and time.monotonic() < deadline:
                    time.sleep(0.1)
                    continue
                os.close(fd)
                if exc.errno not in _CONTENDED:
                    raise
                raise RuntimeError(
                    f"Veri klasörü başka bir stemlab sunucusu tarafından kullanılıyor: {self.root}"
                ) from exc

    # -- yollar ---------------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.fullmatch(job_id):
            raise ValueError("geçersiz iş kimliği")
        return self.jobs / job_id

    def stem_path(self, job_id: str, name: str) -> Path:
        if not STEM_NAME_RE.fullmatch(name):
            raise ValueError("geçersiz kanal adı")
        return self.job_dir(job_id) / "stems" / f"{name}.wav"

    def preview_path(self, job_id: str, name: str) -> Path:
        # Kaynağın önizlemesi "_source" adıyla saklanır; kanal adlarıyla çakışmaz.
        if not STEM_NAME_RE.fullmatch(name):
            raise ValueError("geçersiz kanal adı")
        return self.job_dir(job_id) / "preview" / f"{name}.mp3"

    def peaks_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "peaks.json"

    def new_job_id(self) -> str:
        while True:
            job_id = uuid.uuid4().hex[:12]
            if not (self.jobs / job_id).exists():
                return job_id

    def new_tmp(self, prefix: str) -> Path:
        """Geçici klasör; çağıran ``janitor.discard`` ile siler."""
        return Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=self.tmp))

    # -- iş kayıtları -----------------------------------------------------------
    def write_record(self, directory: Path, record: StoredJob) -> None:
        target = directory / "job.json"
        partial = directory / "job.json.tmp"
        with open(partial, "w", encoding="utf-8") as fh:
            json.dump(record.model_dump(), fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        fsutil.replace(partial, target)

    def load_records(self) -> list[StoredJob]:
        records: list[StoredJob] = []
        for directory in list(self.jobs.iterdir()):
            if not directory.is_dir() or not JOB_ID_RE.fullmatch(directory.name):
                continue
            if (directory / DELETED_MARKER).exists():
                self.janitor.discard(directory)
                continue
            try:
                record = StoredJob.model_validate_json((directory / "job.json").read_bytes())
                if record.id != directory.name:
                    raise ValueError("kimlik klasör adıyla uyuşmuyor")
                if not all(STEM_NAME_RE.fullmatch(s.name) for s in record.stems):
                    raise ValueError("geçersiz kanal adı")
            except (OSError, ValueError) as exc:
                log.warning("İş kaydı okunamadı, atlandı: %s (%s)", directory, exc)
                continue
            records.append(record)
        return records

    def mark_deleted(self, job_id: str) -> None:
        try:
            (self.job_dir(job_id) / DELETED_MARKER).touch()
        except OSError:
            log.warning("Silme işareti yazılamadı: %s", job_id, exc_info=True)

    def adopt(self, staged: Path, job_id: str) -> None:
        """Yükleme klasörünü iş klasörüne dönüştürür (yeni yazılmış dosyayı virüs
        tarayıcısı bir süre açık tutabilir)."""
        fsutil.replace(staged, self.job_dir(job_id), patience=10.0)

    def remove_job(self, job_id: str) -> None:
        """Klasörü önce kenara taşır, sonra siler. Windows'ta içinde açık dosya varsa
        taşınamaz; yerinde silinir, kilitli kalanlar arka planda silinir."""
        directory = self.job_dir(job_id)
        target = self.tmp / f"deleted-{job_id}"
        try:
            os.replace(directory, target)
        except FileNotFoundError:
            return
        except OSError:
            target = directory
        self.janitor.discard(target, patience=0.5)

    def remove_outputs(self, job_id: str) -> None:
        for name in ("stems", "preview", "peaks.json", "peaks.json.tmp"):
            self.janitor.discard(self.job_dir(job_id) / name, patience=0.5)
