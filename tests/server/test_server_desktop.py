"""Masaüstü köprüsü: klasör seçme, açma ve klasöre dışa aktarma."""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar
from urllib.parse import unquote

import pytest
from server_helpers import done_job, held_open, local_client, wait_for
from stub_engine import StubEngine

from stemlab.server import exports, folders
from stemlab.server.app import create_app
from stemlab.server.schemas import with_stem_labels


class FakeBridge:
    def __init__(self) -> None:
        self.answer: Path | None = None
        self.gate: threading.Event | None = None
        self.showing = threading.Event()
        self.initial: list[Path | None] = []
        self.opened: list[Path] = []
        self.error: Exception | None = None
        self.available = True

    def pick_folder(self, initial: Path | None = None) -> Path | None:
        self.initial.append(initial)
        self.showing.set()
        if self.gate is not None:
            self.gate.wait(60)
        if self.error is not None:
            raise self.error
        return self.answer

    def open_folder(self, path: Path) -> None:
        if self.error is not None:
            raise self.error
        self.opened.append(path)


class WarningEngine(StubEngine):
    warnings: ClassVar[list[str]] = [
        "vocals: tepe düzeyi +1,2 dBFS, 0 dBFS üstü kırpıldı.",
        "Miks: kısıldı.",
    ]

    def export_with_warnings(self, stems, out_dir, options):
        return self.export(stems, out_dir, options), self.warnings


def windows_error(code: int) -> OSError:
    error = OSError(errno.EINVAL, "windows", None, code)
    if sys.platform != "win32":
        error.winerror = code
    return error


@pytest.fixture
def bridge() -> FakeBridge:
    return FakeBridge()


@pytest.fixture
def desktop(engine, data_dir, bridge):
    with local_client(create_app(engine, data_dir, desktop=bridge)) as c:
        yield c


@pytest.fixture
def target(tmp_path) -> Path:
    folder = tmp_path / "Müziklerim (yeni)"
    folder.mkdir()
    return folder


def pick(client, bridge, folder: Path) -> str:
    bridge.answer = folder
    chosen = client.post("/api/system/pick-folder").json()["path"]
    assert chosen == str(folder)
    return chosen


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_endpoints_do_not_exist_without_a_bridge(client, target):
    assert client.get("/api/system").json()["desktop"] is False
    job_id = done_job(client)["id"]
    for path, body in (
        ("/api/system/pick-folder", {}),
        ("/api/system/open-folder", {"which": "data"}),
        (f"/api/jobs/{job_id}/export-to-folder", {"folder": str(target)}),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 404 and response.json()["detail"]
    assert names(target) == []


def test_pick_folder(desktop, bridge, target):
    assert desktop.get("/api/system").json()["desktop"] is True
    assert desktop.post("/api/system/pick-folder").json() == {"path": None}
    pick(desktop, bridge, target)
    pick(desktop, bridge, target)
    assert bridge.initial == [None, None, target]
    bridge.error = RuntimeError("pencere yok")
    assert desktop.post("/api/system/pick-folder").status_code == 500
    bridge.error = None
    pick(desktop, bridge, target)


def test_open_dialog_does_not_block_other_requests(desktop, bridge, target):
    bridge.gate = threading.Event()
    bridge.answer = target
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(desktop.post, "/api/system/pick-folder")
        assert bridge.showing.wait(30)
        assert desktop.get("/api/health").status_code == 200
        assert desktop.post("/api/system/pick-folder").status_code == 409
        assert not waiting.done()
        bridge.gate.set()
        assert waiting.result(60).json() == {"path": str(target)}


def test_open_folder(desktop, bridge, target, data_dir, isolated_home):
    url = "/api/system/open-folder"
    for which in ("data", "models", "logs"):
        assert desktop.post(url, json={"which": which}).status_code == 204
    assert bridge.opened == [data_dir.resolve(), isolated_home / "models", isolated_home / "logs"]
    assert bridge.opened[-1].is_dir()
    for body in ({"path": str(target)}, {"path": str(target.parent)}, {"path": ""}):
        assert desktop.post(url, json=body).status_code == 403
    chosen = pick(desktop, bridge, target)
    assert desktop.post(url, json={"path": chosen}).status_code == 204
    assert bridge.opened[-1] == target
    for body in ({}, {"which": "x"}, {"which": "data", "path": chosen}):
        assert desktop.post(url, json=body).status_code == 422
    bridge.error = OSError("explorer yok")
    assert desktop.post(url, json={"path": chosen}).status_code == 500
    target.rmdir()
    assert desktop.post(url, json={"path": chosen}).status_code == 404


def test_export_to_folder_never_overwrites(desktop, bridge, target, engine, data_dir):
    job_id = done_job(desktop, filename="Güneşli Gün.mp3")["id"]
    url = f"/api/jobs/{job_id}/export-to-folder"
    assert desktop.post(url, json={"folder": str(target)}).status_code == 403
    assert desktop.post(url, json={}).status_code == 422
    folder = pick(desktop, bridge, target)
    mine = target / "Güneşli Gün - bass.wav"
    mine.write_bytes(b"kullanicinin dosyasi")
    (target / "Güneşli Gün - drums.wav").mkdir()

    body = {"folder": folder, "stems": ["bass", "drums", "vocals"]}
    response = desktop.post(url, json=body)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "folder": folder,
        "files": [
            "Güneşli Gün - bass (2).wav",
            "Güneşli Gün - drums (2).wav",
            "Güneşli Gün - vocals.wav",
        ],
        "warnings": [],
    }
    assert mine.read_bytes() == b"kullanicinin dosyasi"
    again = desktop.post(url, json=body).json()["files"]
    assert again[0] == "Güneşli Gün - bass (3).wav" and again[2] == "Güneşli Gün - vocals (2).wav"
    assert len(names(target)) == 8  # geçici klasör kalmadı
    assert (target / again[0]).stat().st_size > 100_000
    assert (
        desktop.post(url, json={**body, "layout": "multichannel", "format": "mp3"}).status_code
        == 422
    )
    assert not any((data_dir / "tmp").iterdir())


@pytest.mark.parametrize(
    ("error", "status", "text"),
    [
        (OSError(errno.ENAMETOOLONG, "uzun"), 422, "daha kısa"),
        (windows_error(206), 422, "daha kısa"),
        (windows_error(123), 422, "daha kısa"),
        (windows_error(3), 422, "daha kısa"),
        (windows_error(112), 507, "yer yok"),
        (OSError(errno.ENOSPC, "dolu"), 507, "yer yok"),
        (PermissionError(errno.EACCES, "izin"), 403, "yazma izni"),
        (OSError(errno.EROFS, "salt okunur"), 403, "yazma izni"),
        (ValueError("AIFF sınırı"), 422, "AIFF sınırı"),
        (RuntimeError("x"), 500, "yazılamadı"),
    ],
)
def test_failed_export_leaves_nothing(desktop, bridge, target, engine, error, status, text):
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    engine.export_error = error
    response = desktop.post(f"/api/jobs/{job_id}/export-to-folder", json={"folder": folder})
    assert response.status_code == status
    assert text in response.json()["detail"]
    assert names(target) == []


def test_full_disk_reported_by_the_audio_library(desktop, bridge, target, engine, monkeypatch):
    """libsndfile dolu diskte OSError değil kendi hatasını verir; boş alana bakılır."""
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    engine.export_error = RuntimeError("Error : write failed")
    usage = shutil.disk_usage(target)
    monkeypatch.setattr(exports.shutil, "disk_usage", lambda _: usage._replace(free=1000))
    base = f"/api/jobs/{job_id}"
    assert desktop.post(f"{base}/export-to-folder", json={"folder": folder}).status_code == 507
    assert desktop.post(f"{base}/export", json={}).status_code == 507


def test_failure_halfway_removes_already_placed_files(desktop, bridge, target, monkeypatch):
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    (target / "benim.txt").write_text("x")
    real = folders._place
    count = [0]

    def failing(source, destination):
        count[0] += 1
        if count[0] == 3:
            raise OSError(errno.EIO, "bağlantı koptu")
        return real(source, destination)

    monkeypatch.setattr(folders, "_place", failing)
    response = desktop.post(f"/api/jobs/{job_id}/export-to-folder", json={"folder": folder})
    assert response.status_code == 500
    assert names(target) == ["benim.txt"]


def test_folder_disappears(desktop, bridge, target):
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    target.rmdir()
    response = desktop.post(f"/api/jobs/{job_id}/export-to-folder", json={"folder": folder})
    assert response.status_code == 404 and "bulunamadı" in response.json()["detail"]
    assert not target.exists()


def test_locked_temporary_file_is_removed_later(desktop, bridge, target, engine, monkeypatch):
    """Virüs tarayıcısı geçici klasördeki bir dosyayı açık tutarken aktarım başarısız olur."""
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    locks = []

    def export(stems, out_dir, options):
        (out_dir / "yarim.wav").write_bytes(b"x")
        locks.append(held_open(out_dir / "yarim.wav"))
        locks[0].__enter__()
        raise RuntimeError("x")

    monkeypatch.setattr(engine, "export", export)
    try:
        response = desktop.post(f"/api/jobs/{job_id}/export-to-folder", json={"folder": folder})
        assert response.status_code == 500
    finally:
        locks[0].__exit__(None, None, None)
    wait_for(lambda: names(target) == [])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows yol karşılaştırması")
def test_picked_folder_matches_regardless_of_case_on_windows(desktop, bridge, target):
    pick(desktop, bridge, target)
    other = str(target).swapcase().replace("\\", "/")
    assert desktop.post("/api/system/open-folder", json={"path": other}).status_code == 204


def test_export_warnings(data_dir, bridge, target):
    expected = ["Vokal: tepe düzeyi +1,2 dBFS, 0 dBFS üstü kırpıldı.", "Miks: kısıldı."]
    with local_client(create_app(WarningEngine(), data_dir, desktop=bridge)) as client:
        base = f"/api/jobs/{done_job(client)['id']}"
        for response in (
            client.post(f"{base}/export", json={}),
            client.post(f"{base}/export", json={"layout": "mixdown"}),
            client.get(f"{base}/stems/vocals/download"),
        ):
            header = response.headers["x-stemlab-warnings"]
            assert header.isascii() and json.loads(unquote(header)) == expected
        folder = pick(client, bridge, target)
        body = {"folder": folder, "stems": ["vocals"]}
        result = client.post(f"{base}/export-to-folder", json=body).json()
        assert result["warnings"] == expected


def test_stem_ids_in_messages_become_labels(client):
    assert with_stem_labels("vocals: tepe") == "Vokal: tepe"
    assert with_stem_labels("Vokal: tepe") == "Vokal: tepe"
    assert with_stem_labels("Miks 0 dBFS") == "Miks 0 dBFS"
    url = f"/api/jobs/{done_job(client)['id']}/export"
    assert client.post(url, json={"stems": ["snare"]}).json()["detail"].endswith(": Trampet")


def test_no_window_means_no_desktop_mode(desktop, bridge, target):
    """Tarayıcıya düşülünce (ya da pencere kapanınca) karar her istekte yeniden verilir."""
    job_id = done_job(desktop)["id"]
    chosen = pick(desktop, bridge, target)
    export_url = f"/api/jobs/{job_id}/export-to-folder"
    bridge.available = False
    assert desktop.get("/api/system").json()["desktop"] is False
    for path, body in (
        ("/api/system/pick-folder", {}),
        ("/api/system/open-folder", {"path": chosen}),
        (export_url, {"folder": chosen}),
        (export_url, {}),
    ):
        assert desktop.post(path, json=body).status_code == 404
    assert desktop.post("/api/system/open-folder", json={"which": "logs"}).status_code == 204
    bridge.available = True
    assert desktop.get("/api/system").json()["desktop"] is True
    assert desktop.post(export_url, json={"folder": chosen}).status_code == 200


def test_busy_during_export_to_folder(engine, data_dir, bridge, target):
    app = create_app(engine, data_dir, desktop=bridge)
    with local_client(app) as client, ThreadPoolExecutor(1) as pool:
        job_id = done_job(client)["id"]
        folder = pick(client, bridge, target)
        wait_for(lambda: not app.state.is_busy())
        engine.export_gate = threading.Event()
        url = f"/api/jobs/{job_id}/export-to-folder"
        export = pool.submit(client.post, url, json={"folder": folder})
        assert engine.export_started.wait(30)
        assert app.state.is_busy() is True
        engine.export_gate.set()
        assert export.result(60).status_code == 200
        assert app.state.is_busy() is False


def test_stale_temporary_folders_are_removed(desktop, bridge, target):
    job_id = done_job(desktop)["id"]
    folder = pick(desktop, bridge, target)
    old = time.time() - 2 * 3600

    def make(name: str, *, file_is_old: bool) -> Path:
        path = target / name
        path.mkdir()
        (path / "a.wav").write_bytes(b"x")
        if file_is_old:
            os.utime(path / "a.wav", (old, old))
        os.utime(path, (old, old))
        return path

    stale = make(".stemlab-0123abcd.tmp", file_is_old=True)
    active = make(".stemlab-89abcdef.tmp", file_is_old=False)  # hâlâ yazılıyor
    foreign = make(".stemlab-benim.tmp", file_is_old=True)
    body = {"folder": folder, "stems": ["bass"]}
    assert desktop.post(f"/api/jobs/{job_id}/export-to-folder", json=body).status_code == 200
    assert not stale.exists() and active.exists() and foreign.exists()


def test_no_warning_header_without_warnings(client):
    response = client.post(f"/api/jobs/{done_job(client)['id']}/export", json={})
    assert "x-stemlab-warnings" not in response.headers
