"""Genel uç noktalar, web arayüzünün sunulması, CORS."""

from __future__ import annotations

import sys
import threading
import types

import pytest
from server_helpers import local_client, upload, wait_for

from stemlab.server import web
from stemlab.server.app import create_app
from stemlab.server.schemas import STEM_COLORS, STEM_LABELS
from stemlab.types import MAIN_STEMS, SUBSTEM_PARENTS


def test_health_and_presets(client):
    wait_for(lambda: client.get("/api/health").json()["ready"])
    assert client.get("/api/health").json() == {
        "status": "ok",
        "version": "0.1.0",
        "device": "cpu",
        "device_name": "Stub CPU",
        "backend": "stub",
        "ready": True,
    }
    presets = client.get("/api/presets").json()
    assert set(presets[0]) == {
        "id", "label", "description", "stems", "models",
        "supports_drum_split", "supports_vocal_split", "supports_other_split", "relative_speed",
    }  # fmt: skip
    assert [p["supports_other_split"] for p in presets] == [False, True, True]


def test_every_stem_has_label_and_distinct_color():
    names = {*MAIN_STEMS, *SUBSTEM_PARENTS}
    assert set(STEM_LABELS) == set(STEM_COLORS) == names
    assert len(set(STEM_COLORS.values())) == len(names)


def test_ui_not_built(client):
    response = client.get("/")
    assert response.status_code == 200 and "derlenmemiş" in response.text
    assert client.get("/gecmis").status_code == 404


def test_web_dist_with_spa_fallback(engine, tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>arayuz</html>")
    (dist / "assets" / "app.js").write_text("1")
    (tmp_path / "gizli.txt").write_text("gizli")
    monkeypatch.setenv("STEMLAB_WEB_DIST", str(dist))
    with local_client(create_app(engine, tmp_path / "data")) as client:
        assert "arayuz" in client.get("/").text
        assert "arayuz" in client.get("/gecmis/123").text
        assert "javascript" in client.get("/assets/app.js").headers["content-type"]
        assert client.get("/assets/yok.js").status_code == 404
        for path in (
            "/%2e%2e/gizli.txt",
            "/..%5cgizli.txt",
            "/%5c%5csunucu%5cpay",
            "/C:/x",
            "///s/p",
        ):
            response = client.get(path)
            assert response.status_code == 200 and "arayuz" in response.text, path
        for path in ("/api", "/api/yok", "/api/jobs/x/yok"):
            response = client.get(path)
            assert response.status_code == 404
            assert response.headers["content-type"] == "application/json"
        assert client.post("/api/yok").status_code == 404


@pytest.mark.parametrize("enabled", [True, False])
def test_dev_cors(engine, data_dir, monkeypatch, enabled):
    monkeypatch.setenv("STEMLAB_DEV_CORS", "1" if enabled else "0")
    with local_client(create_app(engine, data_dir)) as client:
        headers = client.get("/api/health", headers={"Origin": "http://localhost:5173"}).headers
    assert ("access-control-allow-origin" in headers) is enabled


def test_default_engine_and_data_dir(engine, data_dir, monkeypatch):
    module = types.ModuleType("stemlab.engine")
    module.get_engine = lambda: engine
    monkeypatch.setitem(sys.modules, "stemlab.engine", module)
    monkeypatch.delenv("STEMLAB_DATA", raising=False)
    monkeypatch.setenv("STEMLAB_HOME", str(data_dir))
    with local_client(create_app()) as client:
        wait_for(lambda: client.get("/api/health").json()["backend"] == "stub")
    assert (data_dir / "data" / "jobs").is_dir()


def test_web_ui_lookup_order(tmp_path, monkeypatch):
    package = tmp_path / "repo" / "src" / "stemlab"
    monkeypatch.setattr(web, "__file__", str(package / "server" / "web.py"))
    monkeypatch.delenv("STEMLAB_WEB_DIST", raising=False)
    monkeypatch.chdir(tmp_path)
    root = tmp_path.resolve()
    assert web.web_dist_dir() == root / "web" / "dist"
    for folder in (root / "repo" / "web" / "dist", root / "repo" / "src" / "stemlab" / "webui"):
        folder.mkdir(parents=True)
        assert web.web_dist_dir() != folder  # index.html yokken atlanır
        (folder / "index.html").write_text("x")
        assert web.web_dist_dir() == folder
    monkeypatch.setenv("STEMLAB_WEB_DIST", str(tmp_path / "baska"))
    assert web.web_dist_dir() == root / "baska"


def test_health_answers_before_the_device_is_known(engine, data_dir):
    engine.device_gate = threading.Event()  # torch'un yüklenmesi sürüyor
    with local_client(create_app(engine, data_dir)) as client:
        for path in ("/api/health", "/api/system"):
            body = client.get(path).json()
            assert body["device"] == "cpu" and body["ready"] is False
            assert body["device_name"] == "Aygıt belirleniyor…"
        assert client.get("/api/health").json()["status"] == "ok"
        engine.device_gate.set()
        wait_for(lambda: client.get("/api/health").json()["ready"])
        assert client.get("/api/system").json()["device_name"] == "Stub CPU"


@pytest.mark.parametrize("error", [ImportError("DLL load failed"), SystemExit(1)])
def test_broken_torch_does_not_break_health_or_system(engine, data_dir, error):
    engine.device_error = error
    with local_client(create_app(engine, data_dir)) as client:
        wait_for(lambda: client.get("/api/health").json()["ready"])
        for path in ("/api/health", "/api/system"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.json()["device"] == "cpu"
            assert "PyTorch" in response.json()["device_name"]


def test_responses_cannot_be_framed(client):
    foreign = {"Host": "evil.example"}
    for response in (
        client.get("/"),
        client.get("/api/health"),
        client.get("/api/docs"),
        client.get("/api/yok"),
        client.get("/", headers=foreign),
    ):
        assert response.headers["content-security-policy"] == "frame-ancestors 'none'"
        assert response.headers["x-frame-options"] == "DENY"


def test_is_busy_follows_the_queue(engine, data_dir):
    app = create_app(engine, data_dir)
    with local_client(app) as client:
        assert app.state.is_busy() is False
        engine.gate = threading.Event()
        upload(client)
        assert app.state.is_busy() is True
        engine.gate.set()
        wait_for(lambda: not app.state.is_busy())
