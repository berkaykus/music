"""FastAPI uygulaması. Uç noktalar docs/ARCHITECTURE.md içindeki tanımı izler.

Engelleyici işler ``def`` uç noktalarda (Starlette iş parçacığı havuzu) ya da
``run_in_threadpool`` ile yapılır; olay döngüsünde motor çağrısı yoktur.
"""

from __future__ import annotations

import errno
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import ValidationError

from stemlab import __version__, paths
from stemlab.types import DesktopBridge, Engine, ExportFormat

from .device import DeviceProbe
from .exports import run_export
from .folders import DesktopFolders, export_to_folder, write_to_folder
from .guard import LocalRequestGuard, NoFraming
from .jobs import JobEntry, JobManager, MissingFileError
from .notes import NotesManager
from .online import install_online, load_config, require_preset
from .pitching import ORIGINAL, PitchManager
from .previews import SOURCE_PREVIEW
from .schemas import (
    BitDepthIn,
    ChordsRequest,
    ExportRequest,
    FolderExportOut,
    FolderExportRequest,
    HealthOut,
    Job,
    JobOptions,
    NotesFolderRequest,
    NotesOut,
    NotesRequest,
    OpenFolderRequest,
    PeaksOut,
    PickedFolderOut,
    PitchOut,
    PitchSettings,
    PresetOut,
)
from .storage import Storage, safe_base_name
from .system import GpuPackTask, build_system_router, system_folders
from .uploads import receive_upload
from .web import build_web_router, web_dist_dir

log = logging.getLogger("stemlab.server")

PING_SECONDS = 15.0
DELETE_WAIT_SECONDS = 30.0

_UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "options": {
                            "type": "string",
                            "description": 'JSON: {"preset","auto_split",'
                            '"split_drums","split_vocals","split_other"}',
                        },
                    },
                }
            }
        },
    }
}


# Uç nokta bağımlılıkları modül düzeyindedir: ertelenmiş tip açıklamaları
# (``from __future__ import annotations``) yerel adları çözemez.
async def _get_entry(job_id: str, request: Request) -> JobEntry:
    entry = request.app.state.jobs.get(job_id)
    if entry is None:
        raise HTTPException(404, "İş bulunamadı.")
    return entry


async def _get_done_job(entry: Entry, request: Request) -> Job:
    job = request.app.state.jobs.snapshot(entry)
    if job.status != "done":
        raise HTTPException(409, "Bu iş henüz tamamlanmadı ya da kanalları yok.")
    return job


async def _get_stem(name: str, job: DoneJob) -> str:
    if name not in {s.name for s in job.stems}:
        raise HTTPException(404, "Bu işte böyle bir kanal yok.")
    return name


Entry = Annotated[JobEntry, Depends(_get_entry)]
DoneJob = Annotated[Job, Depends(_get_done_job)]
StemName = Annotated[str, Depends(_get_stem)]
Points = Annotated[int, Query(ge=1, le=20000)]
# Ton sürümü (GET .../pitch yanıtındaki "versions"); verilmezse kanalın geçerli sesi.
Version = Annotated[str | None, Query(max_length=8)]


def create_app(
    engine: Engine | None = None,
    data_dir: Path | None = None,
    desktop: DesktopBridge | None = None,
    bind_host: str = "127.0.0.1",
) -> FastAPI:
    """Uygulamayı kurar. İş kuyruğu lifespan ile başlar (testte ``with TestClient(app)``).

    ``desktop`` verilirse klasör uç noktaları açılır. ``bind_host`` sunucunun dinleyeceği
    adrestir; istek denetimi buna göre yapılır (kapı, gelen bağlantıdan okunur).
    """
    online = load_config(bind_host)
    if online is not None and desktop is not None:
        raise ValueError("Masaüstü penceresi çevrimiçi kipte açılamaz; 'stemlab serve' kullanın.")
    if engine is None:
        from stemlab.engine import get_engine

        engine = get_engine()
    storage = Storage(Path(data_dir) if data_dir else paths.data_dir())
    manager = JobManager(engine, storage)
    pitch = PitchManager(engine, storage, separating=manager.is_separating)
    notes = NotesManager(storage, separating=manager.is_separating)
    gpu_task = GpuPackTask()
    # torch yüklenince paketin durumu (etkin mi) değişmiş olabilir.
    device = DeviceProbe(engine, on_ready=gpu_task.status.invalidate)
    folders = DesktopFolders(desktop) if desktop is not None else None
    max_upload = int(float(os.environ.get("STEMLAB_MAX_UPLOAD_MB") or 1024) * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(manager.start)
        gpu_task.start_cleanup()
        device.start()
        try:
            yield
        finally:
            await run_in_threadpool(gpu_task.stop)
            await run_in_threadpool(pitch.stop)
            await run_in_threadpool(notes.stop)
            await run_in_threadpool(manager.stop)

    app = FastAPI(
        title="stemlab",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.jobs = manager

    def is_busy() -> bool:
        """Pencere kapatılırken sorulur; süreç içinden, herhangi bir iş parçacığından."""
        exporting = folders is not None and folders.is_exporting()
        working = manager.is_busy() or pitch.is_busy() or notes.is_busy()
        return exporting or working or gpu_task.is_busy()

    app.state.is_busy = is_busy
    dev = online is None and os.environ.get("STEMLAB_DEV_CORS") == "1"
    if dev:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "Content-Disposition",
                "Content-Range",
                "Accept-Ranges",
                "X-Stemlab-Warnings",
            ],
        )
    # Son eklenen en dıştadır: denetim her şeyden önce çalışır.
    if online is None:
        app.add_middleware(LocalRequestGuard, bind_host=bind_host, allow_dev_origins=dev)
    else:
        install_online(app, online, storage.root)
    app.add_middleware(NoFraming)
    _add_error_handlers(app)

    def preview(job: Job, name: str, version: str = ORIGINAL, fixed: bool = True) -> FileResponse:
        """``fixed``: adres hep aynı sesi verir, tarayıcı saklayabilir."""
        if version == ORIGINAL:
            path = storage.preview_path(job.id, name)
        else:
            path = pitch.preview_path(job.id, name, version)
        if not path.is_file():
            raise HTTPException(404, "Dinleme önizlemesi bulunamadı.")
        cache = "private, max-age=3600" if fixed else "no-store"
        return FileResponse(path, media_type="audio/mpeg", headers={"Cache-Control": cache})

    def ensure_not_deleted(job: Job) -> None:
        if manager.get(job.id) is None:  # aktarım sürerken iş silindi
            raise HTTPException(404, "İş bulunamadı.") from None

    def export_files(job: Job, body: ExportRequest) -> FileResponse:
        try:
            with pitch.reading(job, body.pitch) as shifted:
                return run_export(engine, storage, job, body, shifted)
        except HTTPException:
            ensure_not_deleted(job)
            raise

    # -- genel --------------------------------------------------------------------
    @app.get("/api/health")
    async def health() -> HealthOut:
        info = device.state
        return HealthOut(
            version=__version__,
            device=info.device,
            device_name=info.name,
            backend=info.backend,
            ready=info.ready,
        )

    @app.get("/api/presets")
    def presets() -> list[PresetOut]:
        return [PresetOut.model_validate(p, from_attributes=True) for p in engine.list_presets()]

    # -- işler ----------------------------------------------------------------------
    @app.post("/api/jobs", status_code=201, openapi_extra=_UPLOAD_SCHEMA)
    async def create_job(request: Request) -> Job:
        staging = await run_in_threadpool(storage.new_tmp, "upload")
        try:
            upload = await receive_upload(request, staging, max_upload)

            def accept() -> Job:
                options = _parse_options(engine, upload.options)
                require_preset(request, options.preset)
                info = _probe(engine, upload.path)
                return manager.submit(upload.path, upload.filename, info, options)

            return await run_in_threadpool(accept)
        finally:
            storage.janitor.discard(staging)  # başarıda klasör zaten taşınmıştır

    @app.get("/api/jobs")
    def list_jobs() -> list[Job]:
        return manager.list()

    @app.get("/api/jobs/{job_id}")
    def get_job(entry: Entry) -> Job:
        return manager.snapshot(entry)

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(entry: Entry) -> Response:
        pitch.forget(entry.id)
        notes.forget(entry.id)
        if not manager.delete(entry, DELETE_WAIT_SECONDS):
            raise HTTPException(404, "İş bulunamadı.")
        return Response(status_code=204)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(entry: Entry) -> Job:
        return manager.cancel(entry)

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(entry: Entry) -> StreamingResponse:
        async def stream() -> AsyncIterator[str]:
            async for job in manager.events(entry, PING_SECONDS):
                if job is None:
                    yield ": ping\n\n"
                else:
                    yield f"event: job\ndata: {job.model_dump_json()}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # -- ses ------------------------------------------------------------------------
    @app.get("/api/jobs/{job_id}/source/audio")
    def source_audio(job: DoneJob) -> FileResponse:
        return preview(job, SOURCE_PREVIEW)

    @app.get("/api/jobs/{job_id}/stems/{name}/audio")
    def stem_audio(job: DoneJob, name: StemName, v: Version = None) -> FileResponse:
        version = pitch.resolve(job, name, v)
        return preview(job, name, version, fixed=v is not None or version == ORIGINAL)

    @app.get("/api/jobs/{job_id}/source/peaks")
    def source_peaks(entry: Entry, _: DoneJob, points: Points = 1200) -> PeaksOut:
        return PeaksOut(points=points, peaks=manager.peaks(entry, SOURCE_PREVIEW, points))

    @app.get("/api/jobs/{job_id}/stems/{name}/peaks")
    def stem_peaks(
        entry: Entry, job: DoneJob, name: StemName, points: Points = 1200, v: Version = None
    ) -> PeaksOut:
        version = pitch.resolve(job, name, v)
        if version == ORIGINAL:
            peaks = manager.peaks(entry, name, points)
        else:
            peaks = pitch.peaks(job.id, name, version, points)
        return PeaksOut(points=points, peaks=peaks)

    @app.get("/api/jobs/{job_id}/stems/{name}/download", response_class=FileResponse)
    def download_stem(
        job: DoneJob,
        name: StemName,
        format: ExportFormat = "wav",
        bit_depth: BitDepthIn = "24",
        sample_rate: Annotated[int | None, Query()] = None,
        bitrate_kbps: Annotated[int, Query(ge=32, le=512)] = 320,
        shifted: Annotated[bool, Query(alias="pitch")] = True,
    ) -> FileResponse:
        try:
            body = ExportRequest(
                stems=[name],
                format=format,
                bit_depth=bit_depth,
                sample_rate=sample_rate,  # type: ignore[arg-type]
                bitrate_kbps=bitrate_kbps,
                pitch=shifted,
            )
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc
        return export_files(job, body)

    @app.post("/api/jobs/{job_id}/export", response_class=FileResponse)
    def export_job(job: DoneJob, body: ExportRequest) -> FileResponse:
        return export_files(job, body)

    # -- ton ----------------------------------------------------------------------------
    @app.get("/api/jobs/{job_id}/pitch")
    def get_pitch(job: DoneJob) -> PitchOut:
        return pitch.status(job)

    @app.put("/api/jobs/{job_id}/pitch")
    def set_pitch(job: DoneJob, body: PitchSettings) -> PitchOut:
        return pitch.apply(job, body)

    @app.post("/api/jobs/{job_id}/pitch/cancel")
    def cancel_pitch(job: DoneJob) -> PitchOut:
        return pitch.cancel(job)

    # -- nota ---------------------------------------------------------------------------
    @app.get("/api/jobs/{job_id}/notes")
    def get_notes(job: DoneJob) -> NotesOut:
        return notes.status(job)

    @app.post("/api/jobs/{job_id}/notes")
    def start_notes(job: DoneJob, body: NotesRequest | None = None) -> NotesOut:
        return notes.start(job, body)

    @app.post("/api/jobs/{job_id}/notes/cancel")
    def cancel_notes(job: DoneJob) -> NotesOut:
        return notes.cancel(job)

    @app.put("/api/jobs/{job_id}/notes/chords")
    def edit_chords(job: DoneJob, body: ChordsRequest) -> NotesOut:
        return notes.edit_chords(job, body.chords)

    @app.get("/api/jobs/{job_id}/notes/tab")
    def notes_tab(job: DoneJob, part: Literal["bas", "gitar"] = "bas") -> PlainTextResponse:
        return PlainTextResponse(notes.tab(job, part), headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}/notes/files/{name}", response_class=FileResponse)
    def notes_file(job: DoneJob, name: str) -> FileResponse:
        return notes.download(job, name)

    @app.get("/api/jobs/{job_id}/notes/zip", response_class=FileResponse)
    def notes_zip(job: DoneJob) -> FileResponse:
        return notes.archive(job)

    # -- sistem ve masaüstü -----------------------------------------------------------
    app.include_router(
        build_system_router(
            device,
            storage.root,
            storage.jobs,
            gpu_task,
            desktop=lambda: folders is not None and folders.available,
            show_paths=online is None,
        )
    )
    if folders is not None:  # köprü yoksa bu yollar yoktur (404)
        needs_window = [Depends(folders.require_window)]

        @app.post("/api/system/pick-folder", dependencies=needs_window)
        async def pick_folder() -> PickedFolderOut:
            chosen = await folders.pick()
            return PickedFolderOut(path=None if chosen is None else str(chosen))

        @app.post("/api/system/open-folder", status_code=204)
        def open_folder(body: OpenFolderRequest) -> Response:
            if body.which is not None:  # pencere olmasa da (tarayıcı kipi) açılabilir
                target = system_folders(storage.root)[body.which]
                target.mkdir(parents=True, exist_ok=True)
            else:
                folders.require_window()
                target = folders.require_picked(body.path or "")
            folders.open(target)
            return Response(status_code=204)

        @app.post("/api/jobs/{job_id}/export-to-folder", dependencies=needs_window)
        def export_job_to_folder(job: DoneJob, body: FolderExportRequest) -> FolderExportOut:
            folder = folders.require_picked(body.folder)
            try:
                with folders.exporting(), pitch.reading(job, body.pitch) as shifted:
                    return export_to_folder(engine, storage, job, folder, body, shifted)
            except HTTPException:
                ensure_not_deleted(job)
                raise

        @app.post("/api/jobs/{job_id}/notes/to-folder", dependencies=needs_window)
        def notes_to_folder(job: DoneJob, body: NotesFolderRequest) -> FolderExportOut:
            folder = folders.require_picked(body.folder)
            with folders.exporting():
                return write_to_folder(
                    storage,
                    folder,
                    safe_base_name(job.filename),
                    lambda work: (notes.copy(job, body.files, work), []),
                )

    # -- bilinmeyen /api yolları ve web arayüzü (en sonda) -----------------------------
    @app.api_route(
        "/api{rest:path}",
        methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"],
        include_in_schema=False,
    )
    async def unknown_api(rest: str) -> None:
        raise HTTPException(404, "Böyle bir API yolu yok.")

    if online is None:  # çevrimiçi kipte arayüz siteden gelir
        app.include_router(build_web_router(web_dist_dir()))
    return app


def _parse_options(engine: Engine, raw: str | None) -> JobOptions:
    try:
        options = JobOptions.for_new_job(raw)
    except ValidationError as exc:
        raise HTTPException(422, "'options' alanı geçerli bir JSON nesnesi değil.") from exc
    preset = next((p for p in engine.list_presets() if p.id == options.preset), None)
    if preset is None:
        raise HTTPException(422, f"Bilinmeyen ön ayar: {options.preset}")
    if options.auto_split:  # motor split_* alanlarına bakmaz
        return options
    if options.split_drums and not preset.supports_drum_split:
        raise HTTPException(422, f"'{preset.label}' ön ayarı davul alt ayırmasını desteklemiyor.")
    if options.split_vocals and not preset.supports_vocal_split:
        raise HTTPException(422, f"'{preset.label}' ön ayarı vokal alt ayırmasını desteklemiyor.")
    if options.split_other and not preset.supports_other_split:
        raise HTTPException(
            422, f"'{preset.label}' ön ayarı diğer enstrümanların ayrılmasını desteklemiyor."
        )
    return options


def _probe(engine: Engine, path: Path):
    try:
        info = engine.probe(path)
    except FileNotFoundError:  # yüklenen dosya yerinde; eksik olan ffprobe'dur
        log.exception("ffprobe çalıştırılamadı")
        raise HTTPException(500, "Sunucuda ffmpeg/ffprobe bulunamadı.") from None
    except Exception as exc:
        log.info("Yüklenen dosya okunamadı: %s", exc)
        raise HTTPException(
            400, "Dosya okunamadı. Geçerli bir ses dosyası (MP3, WAV, FLAC, M4A…) yükleyin."
        ) from exc
    if info.channels < 1 or info.sample_rate < 1 or not info.duration > 0:
        raise HTTPException(400, "Dosyada çözülebilir ses bulunamadı.")
    return info


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(MissingFileError)
    async def missing_file(_: Request, exc: MissingFileError) -> JSONResponse:
        return JSONResponse({"detail": "Ses dosyası diskte bulunamadı."}, status_code=404)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = dict.fromkeys(
            ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "path"))
            for e in exc.errors()
        )
        names = ", ".join(f for f in fields if f)
        detail = f"Geçersiz değer: {names}" if names else "İstek gövdesi geçersiz."
        return JSONResponse({"detail": detail}, status_code=422)

    @app.exception_handler(OSError)
    async def disk_error(_: Request, exc: OSError) -> JSONResponse:
        log.error("Dosya sistemi hatası", exc_info=exc)
        if exc.errno == errno.ENOSPC:
            return JSONResponse({"detail": "Sunucunun diskinde yer kalmadı."}, status_code=507)
        return JSONResponse({"detail": "Dosya işlemi başarısız oldu."}, status_code=500)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Beklenmeyen bir sunucu hatası oluştu."}, status_code=500)
