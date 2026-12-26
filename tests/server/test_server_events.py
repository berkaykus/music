"""SSE ve olay döngüsünün serbestliği (gerçek uvicorn üzerinde)."""

from __future__ import annotations

import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from server_helpers import done_job, make_wav, upload, wait_for, wait_status

from stemlab.server import app as app_module


@pytest.fixture
def http(live_url):
    with httpx.Client(base_url=live_url, timeout=60) as c:
        yield c


def read_events(url: str, job_id: str, first: threading.Event | None = None) -> list[dict]:
    jobs = []
    with httpx.stream("GET", f"{url}/api/jobs/{job_id}/events", timeout=60) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("event:"):
                assert line == "event: job"
            if line.startswith("data: "):
                jobs.append(json.loads(line[6:]))
                if first is not None:
                    first.set()
    return jobs  # yalnızca sunucu akışı kapatınca buraya gelinir


def test_many_subscribers_and_late_joiner(live_url, http, engine):
    engine.gate = threading.Event()
    engine.steps, engine.step_seconds = 5, 0.05
    job_id = upload(http).json()["id"]
    with ThreadPoolExecutor(4) as pool:
        early = [pool.submit(read_events, live_url, job_id) for _ in range(3)]
        wait_status(http, job_id, "running")
        # son adımdan sonra motor beklemede: yeni olay üretilmiyor
        wait_for(lambda: http.get(f"/api/jobs/{job_id}").json()["message"] == "Adım 5")
        got_state = threading.Event()
        late = pool.submit(read_events, live_url, job_id, got_state)
        assert got_state.wait(10), "geç bağlanan istemci güncel durumu hemen almalı"
        engine.gate.set()
        streams = [f.result(60) for f in [*early, late]]
    for events in streams:
        assert events[-1]["status"] == "done" and len(events[-1]["stems"]) == 6
        assert [e["status"] for e in events].count("done") == 1
        progress = [e["progress"] for e in events]
        assert progress == sorted(progress)
    assert any(e["message"].startswith("Adım") for e in streams[0])
    assert streams[-1][0]["status"] == "running" and streams[-1][0]["progress"] > 0.7


def test_finished_job_sends_one_event_and_closes(live_url, http):
    job = done_job(http)
    assert read_events(live_url, job["id"]) == [job]


@pytest.mark.parametrize("action", ["cancel", "delete"])
def test_stream_ends_on_cancel_and_delete(live_url, http, engine, action):
    engine.gate = threading.Event()
    running, queued = (upload(http).json()["id"] for _ in range(2))
    wait_status(http, running, "running")
    with ThreadPoolExecutor(2) as pool:
        ready = [threading.Event(), threading.Event()]
        streams = [
            pool.submit(read_events, live_url, j, r) for j, r in zip((queued, running), ready)
        ]
        assert all(r.wait(30) for r in ready)
        for job_id in (queued, running):
            if action == "cancel":
                http.post(f"/api/jobs/{job_id}/cancel")
            else:
                http.delete(f"/api/jobs/{job_id}")
        assert [s.result(60)[-1]["status"] for s in streams] == ["cancelled"] * 2


def test_ping_and_disconnect_cleanup(live_url, http, engine, monkeypatch):
    monkeypatch.setattr(app_module, "PING_SECONDS", 0.1)
    engine.gate = threading.Event()
    job_id = upload(http).json()["id"]
    with httpx.stream("GET", f"{live_url}/api/jobs/{job_id}/events", timeout=60) as response:
        assert any(line == ": ping" for line in response.iter_lines())
    engine.gate.set()
    wait_status(http, job_id, "done")


def test_blocking_work_does_not_block_event_loop(http, live_url, engine):
    job_id = done_job(http)["id"]
    engine.gate = threading.Event()
    running = upload(http).json()["id"]
    wait_status(http, running, "running")
    engine.export_gate = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        url = f"{live_url}/api/jobs/{job_id}/export"
        export = pool.submit(httpx.post, url, json={"stems": ["bass"]}, timeout=60)
        assert engine.export_started.wait(30)
        # ayırma da aktarım da beklerken sunucu yanıt vermeyi sürdürür
        assert http.get("/api/jobs").status_code == 200
        assert not export.done()
        engine.export_gate.set()
        assert export.result(60).status_code == 200
    engine.gate.set()


def test_client_disconnects_leave_no_temporary_files(live_url, http, data_dir):
    """Yarıda kesilen yükleme ve yarıda kesilen indirme geçici dosya bırakmaz."""
    job_id = done_job(http, content=make_wav(15))["id"]
    tmp = data_dir / "tmp"

    host, port = live_url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port))) as sock:
        sock.sendall(
            f"POST /api/jobs HTTP/1.1\r\nHost: {host}:{port}\r\n".encode()
            + b"Content-Length: 9999999\r\n"
            b"Content-Type: multipart/form-data; boundary=x\r\n\r\n"
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nabc'
        )
        wait_for(lambda: any(tmp.glob("upload-*")))
    wait_for(lambda: not any(tmp.iterdir()))

    with http.stream("POST", f"/api/jobs/{job_id}/export", json={}) as response:
        assert int(response.headers["content-length"]) > 20_000_000
        next(response.iter_raw(1024))
        assert any(tmp.glob("export-*"))
    wait_for(lambda: not any(tmp.iterdir()))
    assert len(http.get("/api/jobs").json()) == 1
