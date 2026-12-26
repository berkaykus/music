"""Dışa aktarma: seçeneklerin denetimi, geçici klasörde üretim, tek dosya yanıtı."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import mimetypes
import shutil
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from fastapi import HTTPException
from starlette.responses import FileResponse
from starlette.types import Receive, Scope, Send

from stemlab.types import Engine, ExportOptions, StemFile

from .fsutil import Janitor
from .schemas import STEM_LABELS, ExportRequest, Job, with_stem_labels
from .storage import Storage, safe_base_name

if TYPE_CHECKING:
    from .pitching import ShiftedStem

log = logging.getLogger("stemlab.server")

FLAC_MAX_CHANNELS = 8
_DISK_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_NEARLY_FULL = 8 * 1024 * 1024
MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".zip": "application/zip",
}


class TemporaryFileResponse(FileResponse):
    """Gönderim bitince, kesilince ya da hata verince geçici klasörü siler."""

    def __init__(self, path: Path, cleanup_dir: Path, janitor: Janitor) -> None:
        media_type = MEDIA_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0]
        super().__init__(path, filename=path.name, media_type=media_type)
        self._cleanup_dir = cleanup_dir
        self._janitor = janitor

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._janitor.discard(self._cleanup_dir)


def _ancestors(name: str, parents: dict[str, str | None]) -> list[str]:
    """Kanalın bu işteki üst kanalları, yakından uzağa; derinlik sınırı yoktur."""
    chain: list[str] = []
    parent = parents.get(name)
    while parent in parents and parent != name and parent not in chain:
        chain.append(parent)
        parent = parents[parent]
    return chain


def select_stems(job: Job, request: ExportRequest) -> list[str]:
    """İsteği işin gerçek kanallarına göre denetler; olanaksız birleşimler 422 verir."""
    available = {s.name: s.parent for s in job.stems}
    names = list(dict.fromkeys(request.stems or []))
    if not names:
        names = [n for n in available if not _ancestors(n, available)]
    unknown = [n for n in [*names, *request.gains_db] if n not in available]
    if unknown:
        labels = [STEM_LABELS.get(n, n) for n in dict.fromkeys(unknown)]
        raise HTTPException(422, f"Bu işte olmayan kanal: {', '.join(labels)}")

    if request.layout != "separate":
        # Üst kanal, parçalarının toplamıdır: tek dosyada birlikte olurlarsa aynı ses iki kez girer.
        for name in names:
            parent = next((p for p in _ancestors(name, available) if p in names), None)
            if parent is not None:
                part, whole = (STEM_LABELS.get(n, n) for n in (name, parent))
                raise HTTPException(
                    422,
                    f"{part}, {whole} kanalının parçasıdır; ikisi aynı dosyaya birlikte "
                    "konursa ses iki kez girer. Birini seçimden çıkarın.",
                )

    fmt = request.format
    if request.layout == "multichannel":
        if fmt not in ("wav", "flac"):
            raise HTTPException(422, "Çok kanallı tek dosya yalnızca WAV ya da FLAC olabilir.")
        channels = len(names) * 2  # motor her enstrümanı kanal çifti olarak yazar
        if fmt == "flac" and channels > FLAC_MAX_CHANNELS:
            raise HTTPException(
                422,
                f"FLAC en fazla {FLAC_MAX_CHANNELS} ses kanalı taşır, bu seçim {channels} kanal "
                "gerektiriyor. WAV seçin ya da daha az enstrüman işaretleyin.",
            )
    if fmt == "mp3":
        if (request.sample_rate or 0) > 48000:
            raise HTTPException(422, "MP3 en fazla 48000 Hz örnek hızını destekler.")
        if request.bitrate_kbps > 320:
            raise HTTPException(422, "MP3 en fazla 320 kb/sn olabilir.")
    return names


def prepare_export(
    storage: Storage, job: Job, request: ExportRequest, shifted: Mapping[str, ShiftedStem]
) -> tuple[list[StemFile], ExportOptions]:
    """``shifted``: tonu değiştirilmiş kanallar; bunlarda özgün dosyanın yerine geçer."""
    names = select_stems(job, request)
    by_name = {s.name: s for s in job.stems}
    files = [
        StemFile(
            name=n,
            path=shifted[n].path if n in shifted else storage.stem_path(job.id, n),
            parent=by_name[n].parent,
            peak=shifted[n].peak if n in shifted else by_name[n].peak,
            rms_db=shifted[n].rms_db if n in shifted else by_name[n].rms_db,
            silent=by_name[n].silent,
        )
        for n in names
    ]
    if not all(f.path.is_file() for f in files):
        raise HTTPException(404, "Kanal dosyası diskte bulunamadı.")
    gains = {n: g for n, g in request.gains_db.items() if n in names}
    options = ExportOptions(
        format=request.format,
        bit_depth=request.bit_depth,
        sample_rate=request.sample_rate,
        bitrate_kbps=request.bitrate_kbps,
        layout=request.layout,
        gains_db=gains if request.layout == "mixdown" else {},
        base_name=safe_base_name(job.filename),
    )
    return files, options


def write_export(
    engine: Engine, files: list[StemFile], out_dir: Path, options: ExportOptions
) -> tuple[list[Path], list[str]]:
    """Dosyaları yazar; motor destekliyorsa kırpma gibi uyarıları da döndürür."""
    with_warnings = getattr(engine, "export_with_warnings", None)
    if with_warnings is not None:
        outputs, warnings = with_warnings(files, out_dir, options)
    else:
        outputs, warnings = engine.export(files, out_dir, options), []
    if not outputs:
        raise RuntimeError("motor dosya üretmedi")
    return [Path(p) for p in outputs], [with_stem_labels(w) for w in warnings]


def os_errors(exc: BaseException | None) -> Iterator[OSError]:
    """Hatanın kendisi ve ona yol açan işletim sistemi hataları."""
    while exc is not None:
        if isinstance(exc, OSError):
            yield exc
        exc = exc.__cause__ or exc.__context__


def disk_is_full(exc: BaseException, folder: Path) -> bool:
    """libsndfile ve ffmpeg dolu diski ``OSError`` olarak bildirmez; o zaman boş alana bakılır."""
    for error in os_errors(exc):
        if error.errno in _DISK_FULL or getattr(error, "winerror", None) in (39, 112):
            return True
    if isinstance(exc, (OSError, ValueError)):
        return False
    try:
        return shutil.disk_usage(folder).free < _NEARLY_FULL
    except OSError:
        return False


def run_export(
    engine: Engine,
    storage: Storage,
    job: Job,
    request: ExportRequest,
    shifted: Mapping[str, ShiftedStem],
) -> FileResponse:
    """Engelleyici; iş parçacığı havuzunda çağrılır."""
    files, options = prepare_export(storage, job, request, shifted)
    workdir = storage.new_tmp("export")
    try:
        out_dir = workdir / "out"
        out_dir.mkdir()
        outputs, warnings = write_export(engine, files, out_dir, options)
        if len(outputs) == 1:
            result = outputs[0]
        else:
            result = workdir / f"{options.base_name} - kanallar.zip"
            _zip(outputs, result)
        response = TemporaryFileResponse(result, workdir, storage.janitor)
        if warnings:
            response.headers["X-Stemlab-Warnings"] = quote(
                json.dumps(warnings, ensure_ascii=False), safe=""
            )
        return response
    except BaseException as exc:
        full = disk_is_full(exc, workdir)  # geçici dosyalar silinmeden önce bakılır
        storage.janitor.discard(workdir)
        if isinstance(exc, ValueError):
            raise HTTPException(422, f"Dışa aktarma seçenekleri uygun değil: {exc}") from exc
        if not isinstance(exc, Exception):
            raise
        log.exception("Dışa aktarma başarısız: %s", job.id)
        if full:
            raise HTTPException(507, "Sunucunun diskinde yer kalmadı.") from exc
        raise HTTPException(500, "Dışa aktarma başarısız oldu.") from exc


def _zip(files: list[Path], target: Path) -> None:
    """Ses verisi zaten sıkışmaz; ZIP_STORED kullanılır. 4 GB üstünde ZIP64'e geçer."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.name)
            with contextlib.suppress(PermissionError):  # klasörle birlikte silinir
                path.unlink()  # disk kullanımını iki katına çıkarmamak için
