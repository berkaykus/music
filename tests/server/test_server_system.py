"""/api/system ve NVIDIA paketi görevi (gpu_pack modülünün yerine sahte işlevler)."""

from __future__ import annotations

import threading
import time
import types

import httpx
import pytest
from server_helpers import local_client, wait_for

from stemlab import gpu_pack
from stemlab.server.app import create_app
from stemlab.server.system import Cached, folder_size

INSTALL = "/api/system/gpu-pack/install"
CANCEL = "/api/system/gpu-pack/cancel"
REMOVE = "/api/system/gpu-pack/remove"


class FakePack:
    def __init__(self) -> None:
        self.installed = False
        self.gate = threading.Event()
        self.reported = threading.Event()
        self.error: BaseException | None = None
        self.status_calls = 0
        self.status_error: Exception | None = None
        self.installs = 0
        self.cleanups = 0

    def status(self):
        self.status_calls += 1
        if self.status_error is not None:
            raise self.status_error
        fields = {
            "supported": True,
            "nvidia_detected": True,
            "gpu_name": "NVIDIA Deneme",
            "installed": self.installed,
            "active": False,
            "needs_restart": self.installed,
            "cuda_unavailable": False,
            "version": "2.0" if self.installed else None,
            "download_mb": 2600,
            "ileride_eklenen": 1,
        }
        return types.SimpleNamespace(to_dict=lambda: fields)

    def install(self, progress=None, cancel=None) -> None:
        self.installs += 1
        progress(0.4, "İndiriliyor…")
        self.reported.set()
        while not self.gate.is_set():
            if cancel.wait(0.01):
                raise gpu_pack.GpuPackCancelled("Kurulum iptal edildi.")
        if self.error is not None:
            raise self.error
        self.installed = True
        progress(1.0, "Kuruldu.")

    def remove(self) -> None:
        self.installed = False

    def cleanup_leftovers(self) -> None:
        self.cleanups += 1


@pytest.fixture
def pack(monkeypatch) -> FakePack:
    fake = FakePack()
    for name in ("status", "install", "remove", "cleanup_leftovers"):
        monkeypatch.setattr(gpu_pack, name, getattr(fake, name))
    return fake


def task_of(client) -> dict:
    return client.get("/api/system").json()["gpu_pack"]["task"]


def wait_task(client, state: str) -> dict:
    return wait_for(lambda: (t := task_of(client))["state"] == state and t)


def test_system_object(pack, client, data_dir, isolated_home):
    models = isolated_home / "models"
    models.mkdir()
    (models / "a.ckpt").write_bytes(b"x" * 1000)
    (data_dir / "jobs" / "aaaaaaaaaaaa" / "stems").mkdir(parents=True)
    (data_dir / "jobs" / "aaaaaaaaaaaa" / "stems" / "a.wav").write_bytes(b"x" * 500)
    system = wait_for(lambda: (s := client.get("/api/system").json())["ready"] and s)
    assert system["disk"].pop("free_bytes") > 0
    assert system == {
        "version": "0.1.0",
        "desktop": False,
        "device": "cpu",
        "device_name": "Stub CPU",
        "backend": "stub",
        "ready": True,
        "paths": {
            "data": str(data_dir.resolve()),
            "models": str(models),
            "logs": str(isolated_home / "logs"),
        },
        "disk": {"jobs_bytes": 500, "models_bytes": 1000},
        "gpu_pack": {
            "supported": True,
            "nvidia_detected": True,
            "gpu_name": "NVIDIA Deneme",
            "installed": False,
            "active": False,
            "needs_restart": False,
            "cuda_unavailable": False,
            "version": None,
            "download_mb": 2600,
            "ileride_eklenen": 1,  # gpu_pack'e eklenen alanlar aynen geçer
            "task": {"state": "idle", "progress": 0.0, "message": ""},
        },
    }
    wait_for(lambda: pack.cleanups == 1)


def test_pack_status_failure_does_not_break_system(pack, client):
    pack.status_error = OSError("nvidia-smi")
    wait_for(lambda: client.get("/api/system").json()["ready"])
    response = client.get("/api/system")
    assert response.status_code == 200 and response.json()["gpu_pack"]["supported"] is False


def test_pack_verdict_waits_for_torch(pack, engine, data_dir):
    """torch yarı yüklüyken okunan 'yeniden başlatın' bilgisi gösterilmez."""
    pack.installed = True
    engine.device_gate = threading.Event()
    with local_client(create_app(engine, data_dir)) as client:
        assert client.get("/api/system").json()["gpu_pack"]["needs_restart"] is False
        engine.device_gate.set()
        wait_for(lambda: client.get("/api/system").json()["gpu_pack"]["needs_restart"])


def test_busy_during_install(pack, engine, data_dir):
    app = create_app(engine, data_dir)
    with local_client(app) as client:
        client.post(INSTALL)
        assert app.state.is_busy() is True
        pack.gate.set()
        wait_for(lambda: not app.state.is_busy())


def test_missing_models_folder(client):
    assert client.get("/api/system").json()["disk"]["models_bytes"] == 0


def test_install_and_remove(pack, client):
    wait_for(lambda: client.get("/api/system").json()["ready"])
    started = client.post(INSTALL)
    assert started.status_code == 202
    assert started.json()["gpu_pack"]["task"]["state"] == "running"
    assert pack.reported.wait(30)
    task = wait_for(lambda: (t := task_of(client))["progress"] == 0.4 and t)
    assert task["message"] == "İndiriliyor…"
    for path in (INSTALL, REMOVE):
        busy = client.post(path)
        assert busy.status_code == 409 and busy.json()["detail"]
    calls = pack.status_calls
    for _ in range(20):
        client.get("/api/system")
    assert pack.status_calls == calls  # nvidia-smi her sorguda çalışmaz
    pack.gate.set()
    assert wait_task(client, "done") == {"state": "done", "progress": 1.0, "message": "Kuruldu."}
    status = client.get("/api/system").json()["gpu_pack"]
    assert status["installed"] and status["needs_restart"] and pack.installs == 1

    removed = client.post(REMOVE).json()["gpu_pack"]
    assert not removed["installed"] and removed["task"]["state"] == "idle"


def test_cancel_then_install_again(pack, client):
    assert client.post(CANCEL).json()["gpu_pack"]["task"]["state"] == "idle"
    client.post(INSTALL)
    assert client.post(CANCEL).status_code == 200
    assert wait_task(client, "cancelled")["message"] == "Kurulum iptal edildi."
    pack.gate.set()
    assert client.post(INSTALL).status_code == 202
    wait_task(client, "done")


@pytest.mark.parametrize(
    ("error", "message"),
    [(gpu_pack.GpuPackError("Disk dolu."), "Disk dolu."), (KeyError("x"), "beklenmeyen")],
)
def test_failed_install(pack, client, error, message):
    pack.error = error
    pack.gate.set()
    client.post(INSTALL)
    assert message in wait_task(client, "error")["message"]


def test_install_survives_client_disconnect(pack, live_url):
    with httpx.Client(base_url=live_url, timeout=60) as first:
        assert first.post(INSTALL).status_code == 202
    pack.gate.set()
    with httpx.Client(base_url=live_url, timeout=60) as second:
        wait_task(second, "done")


def test_shutdown_stops_the_install(pack, engine, data_dir):
    with local_client(create_app(engine, data_dir)) as client:
        client.post(INSTALL)
        assert pack.reported.wait(30)
    assert "stemlab-gpu-pack" not in {t.name for t in threading.enumerate()}


def test_cached_value_is_refreshed_in_background():
    release = threading.Event()
    values = iter([1, 2, 3])

    def compute() -> int:
        value = next(values)
        if value == 2:
            release.wait(30)
        return value

    cached = Cached(compute, ttl=0.05)
    assert cached.get() == 1
    time.sleep(0.2)
    assert cached.get() == 1  # süresi doldu; yenileme sürerken eski değer hemen döner
    assert cached.get() == 1
    release.set()
    wait_for(lambda: cached.get() >= 2)


def test_folder_size_ignores_missing_folders(tmp_path):
    assert folder_size(tmp_path / "yok") == 0
