from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

import pytest
import uvicorn

sys.path.insert(0, str(Path(__file__).parent))

from server_helpers import local_client, wait_for
from stub_engine import StubEngine

from stemlab import paths
from stemlab.server.app import create_app


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch) -> Path:
    """Testler geliştiricinin gerçek model, günlük ve NVIDIA paketi klasörlerine dokunmasın."""
    # ffmpeg gerçek kullanıcı klasöründe duruyor olabilir (Windows kurulumu): yerini koru.
    tool = Path(paths.ffmpeg_exe())
    if tool.is_file():
        monkeypatch.setenv("STEMLAB_FFMPEG_DIR", str(tool.parent))
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("STEMLAB_HOME", str(home))
    for name in ("STEMLAB_MODELS", "STEMLAB_DATA", "STEMLAB_DEV_CORS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STEMLAB_BACKEND", "fake")  # nota modelleri de indirilmesin
    return home


@pytest.fixture
def engine() -> StubEngine:
    return StubEngine()


@pytest.fixture
def data_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("STEMLAB_WEB_DIST", str(tmp_path / "no-dist"))
    return tmp_path / "data"


@pytest.fixture
def client(engine, data_dir):
    with local_client(create_app(engine, data_dir)) as c:
        yield c


@pytest.fixture
def live_url(engine, data_dir):
    """Gerçek uvicorn: TestClient yanıtları biriktirdiği için akış testleri burada yapılır."""
    config = uvicorn.Config(
        create_app(engine, data_dir), log_level="warning", timeout_graceful_shutdown=2
    )
    server = uvicorn.Server(config)
    sock = socket.create_server(("127.0.0.1", 0))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    wait_for(lambda: server.started)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    server.should_exit = True
    thread.join(60)
    sock.close()
    assert not thread.is_alive()
