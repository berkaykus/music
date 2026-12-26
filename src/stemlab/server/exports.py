"""Dışa aktarma: seçeneklerin denetimi, geçici klasörde üretim, tek dosya yanıtı."""

from __future__ import annotations

import contextlib
import errno
import logging
import mimetypes
import zipfile
from pathlib import Path

from fastapi import HTTPException
from starlette.responses import FileResponse
from starlette.types import Receive, Scope, Send

from stemlab.types import Engine, ExportOptions, StemFile

from .fsutil import Janitor
from .schemas import ExportRequest, Job
from .storage import Storage, safe_base_name

log = logging.getLogger("stemlab.server")

FLAC_MAX_CHANNELS = 8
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


def select_stems(job: Job, request: ExportRequest) -> list[str]:
    """İsteği işin gerçek kanallarına göre denetler; olanaksız birleşimler 422 verir."""
    available = {s.name: s for s in job.stems}
    names = list(dict.fromkeys(request.stems or []))
    if not names:
        names = [s.name for s in job.stems if s.parent is None]
    unknown = [n for n in [*names, *request.gains_db] if n not in available]
    if unknown:
        raise HTTPException(422, f"Bu işte olmayan kanal: {', '.join(dict.fromkeys(unknown))}")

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


def run_export(engine: Engine, storage: Storage, job: Job, request: ExportRequest) -> FileResponse:
    """Engelleyici; iş parçacığı havuzunda çağrılır."""
    names = select_stems(job, request)
    by_name = {s.name: s for s in job.stems}
    files = [
        StemFile(
            name=n,
            path=storage.stem_path(job.id, n),
            parent=by_name[n].parent,
            peak=by_name[n].peak,
            rms_db=by_name[n].rms_db,
            silent=by_name[n].silent,
        )
        for n in names
    ]
    if not all(f.path.is_file() for f in files):
        raise HTTPException(404, "Kanal dosyası diskte bulunamadı.")

    base_name = safe_base_name(job.filename)
    gains = {n: g for n, g in request.gains_db.items() if n in names}
    options = ExportOptions(
        format=request.format,
        bit_depth=request.bit_depth,
        sample_rate=request.sample_rate,
        bitrate_kbps=request.bitrate_kbps,
        layout=request.layout,
        gains_db=gains if request.layout == "mixdown" else {},
        base_name=base_name,
    )
    workdir = storage.new_tmp("export")
    try:
        out_dir = workdir / "out"
        out_dir.mkdir()
        outputs = [Path(p) for p in engine.export(files, out_dir, options)]
        if not outputs:
            raise RuntimeError("motor dosya üretmedi")
        if len(outputs) == 1:
            result = outputs[0]
        else:
            result = workdir / f"{base_name} - kanallar.zip"
            _zip(outputs, result)
        return TemporaryFileResponse(result, workdir, storage.janitor)
    except BaseException as exc:
        storage.janitor.discard(workdir)
        if isinstance(exc, ValueError):
            raise HTTPException(422, f"Dışa aktarma seçenekleri uygun değil: {exc}") from exc
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            raise
        if isinstance(exc, Exception):
            log.exception("Dışa aktarma başarısız: %s", job.id)
            raise HTTPException(500, "Dışa aktarma başarısız oldu.") from exc
        raise


def _zip(files: list[Path], target: Path) -> None:
    """Ses verisi zaten sıkışmaz; ZIP_STORED kullanılır. 4 GB üstünde ZIP64'e geçer."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.name)
            with contextlib.suppress(PermissionError):  # klasörle birlikte silinir
                path.unlink()  # disk kullanımını iki katına çıkarmamak için
