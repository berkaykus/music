"""Derlenmiş web arayüzünün (web/dist) sunulması."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response

# Windows kayıt defteri .js için yanlış tür döndürebiliyor.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

NOT_BUILT = (
    "stemlab sunucusu çalışıyor, ancak web arayüzü derlenmemiş.\n"
    "Derlemek için: cd web && npm install && npm run build\n"
)


def web_dist_dir() -> Path:
    override = os.environ.get("STEMLAB_WEB_DIST")
    if override:
        return Path(override).expanduser().resolve()
    package = Path(__file__).resolve().parents[1]
    for folder in (package / "webui", package.parents[1] / "web" / "dist"):
        if (folder / "index.html").is_file():
            return folder
    return (Path.cwd() / "web" / "dist").resolve()  # paket kurulu, depo klasöründen çalışıyor


def _is_plain(path: str) -> bool:
    """Diske bakmadan önce elenenler: Windows'ta ``\\\\sunucu\\pay`` ya da ``C:`` içeren bir
    yolu yalnızca sorgulamak bile ağa bağlanmaya ya da başka sürücüye erişmeye yol açar."""
    parts = path.split("/")
    return not any(p in ("", ".", "..") or set(p) & {"\\", ":", "\0"} for p in parts)


def build_web_router(dist: Path) -> APIRouter:
    router = APIRouter(include_in_schema=False)

    @router.get("/{path:path}")
    def spa(path: str) -> Response:
        index = dist / "index.html"
        if not index.is_file():
            if path:
                raise HTTPException(404, "Sayfa bulunamadı.")
            return PlainTextResponse(NOT_BUILT)
        if _is_plain(path):
            try:
                target = (dist / path).resolve()
                if target.is_relative_to(dist) and target.is_file():
                    return FileResponse(target)
            except (ValueError, OSError):  # ör. çok uzun ad
                raise HTTPException(404, "Sayfa bulunamadı.") from None
        if path.startswith("assets/"):  # eksik betiğe HTML döndürmek hatayı gizler
            raise HTTPException(404, "Dosya bulunamadı.")
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return router
