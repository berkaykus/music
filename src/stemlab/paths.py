"""İşletim sistemine göre klasörler ve dış programlar (Windows, macOS, Linux).

Motor ve sunucu; model klasörünü, veri klasörünü ve ffmpeg/ffprobe yolunu
yalnızca buradan öğrenir. Böylece Windows'a özgü ayrıntılar tek yerde kalır.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = "stemlab"


def user_root() -> Path:
    """Uygulamanın kullanıcıya ait kök klasörü.

    ``STEMLAB_HOME`` ile değiştirilebilir. Varsayılan:
    Windows ``%LOCALAPPDATA%\\stemlab``, macOS ``~/Library/Application Support/stemlab``,
    Linux ``$XDG_DATA_HOME/stemlab`` ya da ``~/.local/share/stemlab``.
    """
    override = os.environ.get("STEMLAB_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


def models_dir() -> Path:
    """Model dosyalarının saklandığı klasör (``STEMLAB_MODELS`` ile değiştirilebilir)."""
    override = os.environ.get("STEMLAB_MODELS")
    return Path(override).expanduser() if override else user_root() / "models"


def data_dir() -> Path:
    """İşlerin ve ayrılmış kanalların saklandığı klasör (``STEMLAB_DATA``)."""
    override = os.environ.get("STEMLAB_DATA")
    return Path(override).expanduser() if override else user_root() / "data"


def _tool_dirs() -> list[Path]:
    dirs: list[Path] = []
    override = os.environ.get("STEMLAB_FFMPEG_DIR")
    if override:
        dirs.append(Path(override).expanduser())
    # Kurulum programı: <uygulama>\\python\\python.exe ile <uygulama>\\ffmpeg yan yanadır.
    dirs.append(Path(sys.executable).resolve().parent.parent / "ffmpeg")
    # Kurulum betiğinin (windows/install.ps1) ffmpeg'i koyduğu yer.
    dirs.append(user_root() / "bin")
    return dirs


def _find_tool(name: str) -> str:
    exe = name + (".exe" if sys.platform == "win32" else "")
    for folder in _tool_dirs():
        candidate = folder / exe
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name) or name


def ffmpeg_exe() -> str:
    """ffmpeg'in tam yolu; bulunamazsa PATH'te aranmak üzere yalnızca adı."""
    return _find_tool("ffmpeg")


def ffprobe_exe() -> str:
    return _find_tool("ffprobe")


def ensure_tools_on_path() -> None:
    """ffmpeg klasörünü PATH'in başına ekler.

    Kendi çağrılarımız tam yol kullanır; bu, ffmpeg'i adıyla arayan kitaplıklar
    (ör. audio-separator) içindir.
    """
    found = Path(ffmpeg_exe())
    if found.is_absolute():
        folder = str(found.parent)
        parts = os.environ.get("PATH", "").split(os.pathsep)
        if folder not in parts:
            os.environ["PATH"] = os.pathsep.join([folder, *parts])


def subprocess_kwargs() -> dict:
    """``subprocess`` çağrılarına eklenecek ortak seçenekler.

    Windows'ta pencereli uygulamadan ffmpeg çağrılırken siyah konsol
    penceresinin açılıp kapanmasını önler.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}  # type: ignore[attr-defined]
    return {}
