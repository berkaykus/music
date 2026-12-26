"""İstek denetimi: yalnızca sunucunun kendi adresi ve kendi sayfası."""

from __future__ import annotations

import socket

import httpx
import pytest
from server_helpers import done_job, local_client

from stemlab.server.app import create_app

PATHS = ["/", "/assets/x.js", "/api/health", "/api/system", "/api/jobs/aaaaaaaaaaaa/events", "/yok"]


@pytest.mark.parametrize(
    "host", ["127.0.0.1:8000", "localhost:8000", "[::1]:8000", "LocalHost:8000"]
)
def test_own_address_is_accepted(client, host):
    headers = {"Host": host}
    assert client.get("/api/health", headers=headers).status_code == 200
    same = {**headers, "Origin": f"http://{host}"}
    assert client.get("/api/health", headers=same).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.example:8000",
        "evil.example",
        "127.0.0.1:9000",
        "127.0.0.1",
        "127.0.0.1.evil.example:8000",
        "localhost.:8000",
        "user@127.0.0.1:8000",
        "192.168.1.5:8000",
        "testserver",
        "",
        "[::1:8000",
    ],
)
def test_foreign_host_is_rejected_everywhere(client, host):
    for path in PATHS:
        response = client.get(path, headers={"Host": host})
        assert response.status_code == 403, path
        assert "reddedildi" in response.json()["detail"]


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "http://127.0.0.1:5173",
        "http://localhost:8000",  # Host 127.0.0.1 iken başka kaynaktır
        "https://127.0.0.1",
        "http://127.0.0.1:8000.evil.example",
        "file://",
        "http://[bozuk",
        "null",
        "",
    ],
)
def test_foreign_origin_is_rejected(client, engine, origin):
    job_id = done_job(client)["id"]
    headers = {"Origin": origin}
    assert client.delete(f"/api/jobs/{job_id}", headers=headers).status_code == 403
    assert client.post("/api/jobs", files={"file": ("a", b"x")}, headers=headers).status_code == 403
    assert client.options("/api/jobs", headers=headers).status_code == 403
    assert client.get(f"/api/jobs/{job_id}").status_code == 200  # silinmedi


def test_port_is_taken_from_the_connection(engine, data_dir):
    with local_client(create_app(engine, data_dir), "http://127.0.0.1:54321") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health", headers={"Host": "127.0.0.1:8000"}).status_code == 403


def test_upload_is_rejected_before_the_body_is_sent(live_url, data_dir):
    host, port = live_url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=30) as sock:
        sock.sendall(
            f"POST /api/jobs HTTP/1.1\r\nHost: {host}:{port}\r\nOrigin: https://evil.example\r\n"
            "Content-Type: multipart/form-data; boundary=x\r\n"
            "Content-Length: 900000000\r\n\r\n".encode()
        )
        assert sock.recv(64).startswith(b"HTTP/1.1 403")  # gövdeden tek bayt gönderilmedi
    assert not any((data_dir / "tmp").iterdir())
    # denetim gerçek uvicorn üzerinde de kendi adresini tanır
    headers = {"Origin": live_url}
    assert httpx.get(f"{live_url}/api/health", headers=headers).status_code == 200


def test_network_bind_accepts_only_the_addresses_it_listens_on(engine, data_dir):
    lan = "http://192.168.1.5:8000"  # TestClient bunu bağlantının yerel adresi yapar
    with local_client(create_app(engine, data_dir, bind_host="0.0.0.0"), lan) as client:
        name = socket.gethostname()
        for host in ("192.168.1.5:8000", "127.0.0.1:8000", f"{name}:8000"):
            assert client.get("/api/health", headers={"Host": host}).status_code == 200, host
        for host in ("192.168.1.6:8000", "evil.example:8000", "0.0.0.0:8000"):
            assert client.get("/api/health", headers={"Host": host}).status_code == 403, host
        assert client.get("/api/health", headers={"Origin": lan}).status_code == 200
        evil = {"Origin": "http://evil.example:8000"}
        assert client.get("/api/health", headers=evil).status_code == 403


def test_network_bind_to_one_name(engine, data_dir):
    app = create_app(engine, data_dir, bind_host="Studyo.lan")
    with local_client(app, "http://studyo.lan:8000") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health", headers={"Host": "x.lan:8000"}).status_code == 403


def test_loopback_bind_rejects_the_lan_address(engine, data_dir):
    with local_client(create_app(engine, data_dir), "http://192.168.1.5:8000") as client:
        assert client.get("/api/health").status_code == 403


def test_dev_mode_accepts_only_local_pages(engine, data_dir, monkeypatch):
    monkeypatch.setenv("STEMLAB_DEV_CORS", "1")
    with local_client(create_app(engine, data_dir)) as client:
        for origin, status in (("http://localhost:5173", 200), ("https://evil.example", 403)):
            assert client.get("/api/health", headers={"Origin": origin}).status_code == status
        preflight = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
        assert client.options("/api/jobs", headers=preflight).status_code == 200
