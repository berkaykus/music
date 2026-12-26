"""Windows dosya kuralları: açık dosya silinemez, taşınamaz, üzerine yazılamaz.

``held_open`` Windows'ta dosyayı gerçekten açar, diğer sistemlerde kısıtı taklit eder;
testler her iki durumda da çalışır.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import pytest
from server_helpers import (
    done_job,
    held_open,
    local_client,
    make_wav,
    upload,
    wait_for,
    wait_status,
)

from stemlab.server.app import create_app
from stemlab.server.storage import Storage


def test_delete_while_a_preview_is_open(engine, data_dir):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        folder = data_dir / "jobs" / job["id"]
        with held_open(folder / "preview" / "bass.mp3"):
            assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
            assert client.get("/api/jobs").json() == []
            left = {p.name for p in folder.rglob("*") if p.is_file()}
            assert left == {"bass.mp3", ".deleted"}
        wait_for(lambda: not folder.exists())  # dosya bırakılınca arka planda silinir


def test_interrupted_deletion_is_finished_at_next_start(engine, data_dir):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
    folder = data_dir / "jobs" / job["id"]
    with held_open(folder / "job.json"):
        with local_client(create_app(engine, data_dir)) as client:
            client.delete(f"/api/jobs/{job['id']}")
        assert folder.exists()
        with local_client(create_app(engine, data_dir)) as client:  # hâlâ kilitliyken açılış
            assert client.get("/api/jobs").json() == []
    with local_client(create_app(engine, data_dir)) as client:
        assert client.get("/api/jobs").json() == []
        assert not folder.exists()


def test_cancel_then_delete_with_locked_output(client, engine, data_dir):
    engine.gate = threading.Event()
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "running")
    folder = data_dir / "jobs" / job_id
    # İş "running" göründüğü anda sunucu stems klasörünü henüz açmamış olabilir.
    (folder / "stems").mkdir(exist_ok=True)
    (folder / "stems" / "bass.wav").write_bytes(b"yarim")
    with held_open(folder / "stems" / "bass.wav"):
        client.post(f"/api/jobs/{job_id}/cancel")
        wait_status(client, job_id, "cancelled")
        assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    wait_for(lambda: not folder.exists())
    engine.gate = None
    done_job(client)


def saved_status(record) -> str | None:
    try:
        return json.loads(record.read_text("utf-8"))["status"]
    except PermissionError:  # Windows: dosya tam o anda değiştiriliyor
        return None


def test_record_is_saved_despite_a_short_lock(client, engine, data_dir):
    engine.gate = threading.Event()
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "running")
    record = data_dir / "jobs" / job_id / "job.json"
    wait_for(lambda: saved_status(record) == "running")
    with held_open(record):
        cancelling = threading.Thread(target=client.post, args=(f"/api/jobs/{job_id}/cancel",))
        cancelling.start()
        time.sleep(0.5)
    cancelling.join(60)
    wait_for(lambda: saved_status(record) == "cancelled")
    assert not record.with_name("job.json.tmp").exists()


def test_upload_survives_a_virus_scanner(client, engine, data_dir):
    """Yeni yazılan dosya kısa süre başka bir programda açık kalır."""
    release = threading.Event()
    holders = []

    def scan(path):
        opened = threading.Event()

        def hold():
            with held_open(path):
                opened.set()
                release.wait(30)

        holders.append(threading.Thread(target=hold))
        holders[0].start()
        opened.wait(30)
        threading.Timer(0.5, release.set).start()
        engine.after_probe = None

    engine.after_probe = scan
    assert done_job(client)["status"] == "done"
    holders[0].join(30)
    assert not any((data_dir / "tmp").iterdir())


def test_export_cleanup_with_locked_file(client, engine, data_dir, monkeypatch):
    job_id = done_job(client)["id"]
    tmp = data_dir / "tmp"
    real_export = engine.export
    locks = []

    def export(stems, out_dir, options):
        files = real_export(stems, out_dir, options)
        locks.append(held_open(files[0]))
        locks[0].__enter__()
        return files

    monkeypatch.setattr(engine, "export", export)
    try:
        response = client.post(f"/api/jobs/{job_id}/export", json={})
        assert response.status_code == 200 and len(response.content) > 100_000
        assert any(tmp.iterdir())
    finally:
        locks[0].__exit__(None, None, None)
    wait_for(lambda: not any(tmp.iterdir()))


def test_startup_with_locked_leftovers(engine, data_dir):
    leftover = data_dir / "tmp" / "export-eski"
    leftover.mkdir(parents=True)
    (leftover / "a.wav").write_bytes(b"x")
    (leftover / "b.wav").write_bytes(b"x")
    with local_client(create_app(engine, data_dir)) as client:
        assert not leftover.exists()
    leftover.mkdir()
    (leftover / "a.wav").write_bytes(b"x")
    (leftover / "b.wav").write_bytes(b"x")
    with held_open(leftover / "a.wav"):
        client = local_client(create_app(engine, data_dir))
        client.__enter__()
        assert [p.name for p in leftover.iterdir()] == ["a.wav"]
    try:
        wait_for(lambda: not leftover.exists())
        done_job(client)
    finally:
        client.__exit__(None, None, None)


def test_lock_is_released_on_shutdown(tmp_path):
    first, second = Storage(tmp_path), Storage(tmp_path)
    for _ in range(2):
        first.open()
        with pytest.raises(RuntimeError, match="başka bir stemlab sunucusu"):
            second.open()
        first.close()
        second.open()
        second.close()


def test_whole_job_in_folder_with_spaces_and_turkish_letters(engine, tmp_path):
    data_dir = tmp_path / "Müzik Çalışmaları (ığüşöç)" / "stemlab veri"
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client, filename="Güneşli Gün (şarkı).mp3", content=make_wav(1.0))
        assert job["result"]["warnings"] == []
        base = f"/api/jobs/{job['id']}"
        for path in ("source/audio", "stems/bass/audio", "source/peaks", "stems/bass/download"):
            assert client.get(f"{base}/{path}").status_code == 200, path
        assert client.post(f"{base}/export", json={}).status_code == 200
        assert client.delete(base).status_code == 204
    assert not any((data_dir / "jobs").iterdir())
    assert not any((data_dir / "tmp").iterdir())


@pytest.mark.skipif(sys.platform != "win32", reason="yalnızca Windows'ta anlamlı")
def test_held_open_really_locks_on_windows(tmp_path):
    """Yukarıdaki testlerin dayandığı kural; taklidin gerçekle aynı olduğunu gösterir."""
    folder = tmp_path / "klasör"
    folder.mkdir()
    (folder / "a").write_bytes(b"1")
    (folder / "b").write_bytes(b"2")
    with held_open(folder / "a"):
        with pytest.raises(PermissionError):
            (folder / "a").unlink()
        with pytest.raises(PermissionError):
            (folder / "b").replace(folder / "a")
        with pytest.raises(PermissionError):
            folder.rename(tmp_path / "yeni")
