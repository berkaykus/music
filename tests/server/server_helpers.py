"""Sunucu testlerinin ortak yardımcıları."""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

TERMINAL = {"done", "error", "cancelled"}


@contextlib.contextmanager
def held_open(path: Path):
    """Dosya başka bir programda açıkmış gibi davranır.

    Windows'ta dosyayı gerçekten açar. Diğer sistemlerde açık dosya silinebildiği için
    aynı kısıt, silme ve yeniden adlandırma çağrılarında taklit edilir.
    """
    if sys.platform == "win32":
        with open(path, "rb"):
            yield
        return
    locked = str(path)

    def guard(real):
        def call(*args, **kwargs):
            for arg in args[:2]:
                if isinstance(arg, (str, os.PathLike)):
                    target = os.fspath(arg)
                    if locked == target or locked.startswith(target + os.sep):
                        raise PermissionError(errno.EACCES, "dosya kullanımda", target)
            return real(*args, **kwargs)

        return call

    with pytest.MonkeyPatch.context() as patch:
        for name in ("unlink", "remove", "replace", "rename"):
            patch.setattr(os, name, guard(getattr(os, name)))
        yield


def local_client(app, base_url: str = "http://127.0.0.1:8000", **kwargs) -> TestClient:
    """Gerçek kullanımdaki gibi geri döngü adresinden bağlanan istemci. TestClient'ın
    varsayılan ``testserver`` adresini istek denetimi (doğru olarak) reddeder."""
    return TestClient(app, base_url=base_url, **kwargs)


def make_wav(seconds: float = 1.0, rate: int = 44100, channels: int = 2) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    buffer = io.BytesIO()
    sf.write(buffer, np.repeat(tone[:, None], channels, axis=1), rate, format="WAV")
    return buffer.getvalue()


def upload(client, content: bytes | None = None, filename: str = "şarkı.wav", **options):
    """Seçenek verilmezse alt kanalsız, altı kanallı iş açar."""
    return client.post(
        "/api/jobs",
        files={"file": (filename, content or make_wav(), "audio/wav")},
        data={"options": json.dumps({"preset": "studio", "auto_split": False, **options})},
    )


def wait_for(condition, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("zaman aşımı")


def wait_status(client, job_id: str, *statuses: str) -> dict:
    def check():
        job = client.get(f"/api/jobs/{job_id}").json()
        return job if job["status"] in statuses else None

    return wait_for(check)


def done_job(client, **kwargs) -> dict:
    response = upload(client, **kwargs)
    assert response.status_code == 201, response.text
    job = wait_status(client, response.json()["id"], *TERMINAL)
    assert job["status"] == "done", job
    return job
