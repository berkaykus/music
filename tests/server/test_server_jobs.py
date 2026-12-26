"""Kuyruk, iptal, silme, kalıcılık."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from server_helpers import done_job, local_client, make_wav, upload, wait_for, wait_status

from stemlab.server import app as app_module
from stemlab.server.app import create_app

JOB_FIELDS = {
    "id", "filename", "title", "status", "progress", "stage", "message", "queue_position",
    "created_at", "started_at", "finished_at", "options", "source", "stems", "result", "error",
}  # fmt: skip


def test_finished_job_matches_contract(client, data_dir):
    response = upload(client, split_drums=True)
    assert response.status_code == 201
    first = response.json()
    assert set(first) == JOB_FIELDS
    assert first["finished_at"] is None
    assert first["stems"] == [] and first["result"] is None

    job = wait_status(client, first["id"], "done", "error")
    assert job["status"] == "done", job
    assert (job["filename"], job["title"]) == ("şarkı.wav", "şarkı")
    assert job["progress"] == 1.0 and job["queue_position"] == 0
    assert job["created_at"] <= job["started_at"] <= job["finished_at"]
    assert job["created_at"].endswith("Z") and job["finished_at"].endswith("Z")
    assert job["options"] == {
        "preset": "studio", "split_drums": True, "split_vocals": False, "split_other": False,
        "auto_split": False,
    }  # fmt: skip
    assert set(job["source"]) == {"duration", "sample_rate", "channels", "codec", "bit_depth"}
    assert len(job["stems"]) == 12
    assert set(job["stems"][0]) == {
        "name", "label", "parent", "peak", "rms_db", "silent", "color",
    }  # fmt: skip
    assert job["stems"][0]["label"] == "Vokal" and job["stems"][0]["color"] == "#e879f9"
    assert len({s["color"] for s in job["stems"]}) == 12
    # -inf JSON'a yazılamaz, sonlu değere çekilir
    assert job["result"]["reconstruction_error_db"] == -300.0

    folder = data_dir / "jobs" / job["id"]
    expected = {"job.json", "peaks.json", "source.wav", "stems", "preview"}
    # son kayıt, durum yayımlandıktan hemen sonra yazılır
    wait_for(lambda: {p.name for p in folder.iterdir()} == expected)
    assert not any((data_dir / "tmp").iterdir())


def new_options(client, raw: str | None) -> dict:
    data = {} if raw is None else {"options": raw}
    response = client.post("/api/jobs", files={"file": ("a.wav", make_wav())}, data=data)
    assert response.status_code == 201, response.text
    wait_status(client, response.json()["id"], "done")
    return response.json()["options"]


def test_new_jobs_are_split_automatically(client, engine):
    for raw in (None, "", "{}", '{"preset": "balanced"}'):
        assert new_options(client, raw)["auto_split"] is True, raw
        assert engine.last_options.auto_split is True
    # açık seçim, eski istemcinin yalnızca split_* göndermesi dahil, olduğu gibi uygulanır
    for raw in (
        '{"auto_split": false}',
        '{"split_drums": true}',
        '{"preset": "studio", "split_drums": false, "split_vocals": false}',
        '{"split_other": true}',
    ):
        options = new_options(client, raw)
        assert options["auto_split"] is engine.last_options.auto_split is False, raw
        assert options["split_drums"] is engine.last_options.split_drums
        assert options["split_other"] is engine.last_options.split_other


def test_unsupported_split_is_rejected_only_in_manual_mode(client):
    for flag in ("split_drums", "split_vocals", "split_other"):
        response = upload(client, preset="fast", **{flag: True})
        assert response.status_code == 422 and "Hızlı" in response.json()["detail"]
        assert upload(client, preset="fast", auto_split=True, **{flag: True}).status_code == 201


def test_automatic_split_with_nested_channels(client, engine):
    engine.empty = {"drums"}
    job = done_job(client, auto_split=True)
    parents = {s["name"]: s["parent"] for s in job["stems"]}
    assert "kick" not in parents  # boş kanal bölünmez
    assert (parents["lead_vocals"], parents["wind"], parents["sax"]) == ("vocals", "other", "wind")
    labels = {s["name"]: s["label"] for s in job["stems"]}
    assert (labels["wind"], labels["wind_rest"]) == ("Üflemeliler", "Üflemeliler (kalan)")


def test_unknown_channel_names_are_kept(client, engine):
    engine.extra = {"theremin": "other", "theremin_low": "theremin"}
    job = done_job(client)
    stem = next(s for s in job["stems"] if s["name"] == "theremin_low")
    assert (stem["label"], stem["parent"]) == ("theremin_low", "theremin")
    url = f"/api/jobs/{job['id']}"
    for path in ("audio", "peaks", "download"):
        assert client.get(f"{url}/stems/theremin_low/{path}").status_code == 200
    body = {"layout": "mixdown", "stems": ["theremin", "theremin_low"]}
    assert client.post(f"{url}/export", json=body).status_code == 422


def test_jobs_saved_before_automatic_split_still_load(engine, data_dir):
    with local_client(create_app(engine, data_dir)) as client:
        job_id = done_job(client)["id"]
    path = data_dir / "jobs" / job_id / "job.json"
    record = json.loads(path.read_text("utf-8"))
    del record["options"]["auto_split"], record["options"]["split_other"]
    path.write_text(json.dumps(record), "utf-8")
    with local_client(create_app(engine, data_dir)) as client:
        options = client.get(f"/api/jobs/{job_id}").json()["options"]
        assert options["auto_split"] is options["split_other"] is False


def test_one_job_at_a_time_in_order(client, engine):
    engine.gate = threading.Event()
    ids = [upload(client).json()["id"] for _ in range(4)]
    wait_status(client, ids[0], "running")

    def positions():
        return [client.get(f"/api/jobs/{i}").json()["queue_position"] for i in ids]

    assert positions() == [0, 1, 2, 3]
    started = [client.get(f"/api/jobs/{i}").json()["started_at"] for i in ids]
    assert started[0].endswith("Z") and started[1:] == [None] * 3
    assert [j["id"] for j in client.get("/api/jobs").json()] == ids[::-1]
    cancelled = client.post(f"/api/jobs/{ids[1]}/cancel").json()
    assert (cancelled["status"], cancelled["queue_position"]) == ("cancelled", 0)
    assert positions() == [0, 0, 1, 2]

    engine.gate.set()
    for job_id in (ids[0], ids[2], ids[3]):
        wait_status(client, job_id, "done")
    assert engine.calls == [ids[0], ids[2], ids[3]]
    assert engine.max_active == 1
    assert engine.threads == {"stemlab-worker"}


def test_cancel_running_keeps_record(client, engine, data_dir):
    engine.gate = threading.Event()
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "running")
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    job = wait_status(client, job_id, "cancelled")
    assert job["finished_at"] and job["stems"] == [] and job["error"] is None
    assert not (data_dir / "jobs" / job_id / "stems").exists()
    # bitmiş işte iptal etkisizdir
    assert client.post(f"/api/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    # kuyruk çalışmayı sürdürür
    engine.gate = None
    done_job(client)


@pytest.mark.parametrize("failure", [RuntimeError("bellek bitti"), SystemExit(1)])
def test_engine_failure_becomes_error(client, engine, failure):
    engine.fail = failure
    job = wait_status(client, upload(client).json()["id"], "error")
    assert job["error"].startswith("Ayırma başarısız oldu")
    engine.fail = None
    done_job(client)


def test_delete_finished(client, data_dir):
    job_id = done_job(client)["id"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert not (data_dir / "jobs" / job_id).exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert client.delete(f"/api/jobs/{job_id}").status_code == 404


def test_delete_queued(client, engine, data_dir):
    engine.gate = threading.Event()
    ids = [upload(client).json()["id"] for _ in range(2)]
    wait_status(client, ids[0], "running")
    assert client.delete(f"/api/jobs/{ids[1]}").status_code == 204
    assert not (data_dir / "jobs" / ids[1]).exists()
    engine.gate.set()
    wait_status(client, ids[0], "done")
    assert engine.calls == [ids[0]]


def test_delete_running_waits_for_worker(client, engine, data_dir):
    engine.gate = threading.Event()
    engine.cancel_hold = threading.Event()
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "running")
    with ThreadPoolExecutor(1) as pool:
        deletion = pool.submit(client.delete, f"/api/jobs/{job_id}")
        wait_for(lambda: client.get("/api/jobs").json() == [])  # listeden hemen çıkar
        time.sleep(0.3)
        assert not deletion.done()
        assert (data_dir / "jobs" / job_id / "source.wav").exists()
        engine.cancel_hold.set()
        assert deletion.result(60).status_code == 204
    assert engine.active == 0
    assert not (data_dir / "jobs" / job_id).exists()


def test_delete_running_after_timeout_is_finished_by_worker(client, engine, data_dir, monkeypatch):
    monkeypatch.setattr(app_module, "DELETE_WAIT_SECONDS", 0.05)
    engine.gate = threading.Event()
    engine.cancel_hold = threading.Event()
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "running")
    folder = data_dir / "jobs" / job_id
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert folder.exists() and engine.active == 1  # motor hâlâ yazıyor olabilir
    assert client.get("/api/jobs").json() == []
    engine.cancel_hold.set()
    wait_for(lambda: not folder.exists())


def test_restart_reloads_jobs(engine, data_dir):
    with local_client(create_app(engine, data_dir)) as client:
        done = done_job(client)
        engine.gate = threading.Event()
        running, queued = (upload(client).json()["id"] for _ in range(2))
        wait_status(client, running, "running")
    # kapanış çalışan işi keser, kaydı "running" bırakır
    record = json.loads((data_dir / "jobs" / running / "job.json").read_text("utf-8"))
    assert record["status"] == "running"
    (data_dir / "jobs" / "aaaaaaaaaaaa").mkdir()
    (data_dir / "jobs" / "aaaaaaaaaaaa" / "job.json").write_text("{bozuk")

    with local_client(create_app(engine, data_dir)) as client:
        jobs = client.get("/api/jobs").json()
        assert [j["id"] for j in jobs] == [queued, running, done["id"]]
        for job in jobs[:2]:
            assert job["status"] == "error" and "yarıda kaldı" in job["error"]
            assert job["finished_at"]
        assert jobs[2] == done
        assert client.get(f"/api/jobs/{done['id']}/stems/bass/audio").status_code == 200


def test_data_dir_is_not_shared_by_two_servers(client, engine, data_dir):
    second = local_client(create_app(engine, data_dir))
    with pytest.raises(RuntimeError, match="başka bir stemlab sunucusu"), second:
        pass
    done_job(client)


def test_ids_and_unknown_jobs(client):
    for bad in ("zzz", "a1b2c3d4e5f6", "..%2f..%2fetc", "%2e%2e", "..%5c..%5cetc", "C:"):
        response = client.get(f"/api/jobs/{bad}")
        assert response.status_code == 404
        assert response.json()["detail"]


def test_mono_source(client):
    job = done_job(client, content=make_wav(channels=1))
    assert job["source"]["channels"] == 1
