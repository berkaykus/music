"""Ton değiştirme uç noktaları: üretim, yeniden kullanım, iptal, açılış, dışa aktarma."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile

import numpy as np
import pytest
import soundfile as sf
from server_helpers import done_job, held_open, local_client, make_wav, upload, wait_for
from test_server_desktop import FakeBridge

from stemlab.server import pitching
from stemlab.server.app import create_app
from stemlab.server.jobs import JobManager


class FakeShift:
    """Hızlı yer tutucu: sesi yarım tonla ölçekler, çağrıları sayar, istenirse bekletir."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, bool]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.active = 0
        self.most = 0
        self.error: BaseException | None = None
        self.lock = threading.Lock()

    def __call__(self, audio, rate, semitones, preserve_formants=False):
        with self.lock:
            self.calls.append((semitones, preserve_formants))
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            assert self.gate.wait(30)
            if self.error is not None:
                raise self.error
            return audio * np.float32(1 + semitones / 100)
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def fake(monkeypatch):
    fake = FakeShift()
    monkeypatch.setattr(pitching, "shift", fake)
    yield fake
    fake.gate.set()


def put(client, job, semitones, **more) -> dict:
    response = client.put(f"/api/jobs/{job['id']}/pitch", json={"semitones": semitones, **more})
    assert response.status_code == 200, response.text
    return response.json()


def status(client, job) -> dict:
    return client.get(f"/api/jobs/{job['id']}/pitch").json()


def settled(client, job) -> dict:
    def check():
        found = status(client, job)
        return found if found["state"] != "rendering" else None

    return wait_for(check)


def applied(client, job, semitones, **more) -> dict:
    put(client, job, semitones, **more)
    found = settled(client, job)
    assert found["state"] == "idle", found
    return found


def files(data_dir, job) -> set[str]:
    folder = data_dir / "jobs" / job["id"] / "pitch"
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def three(*stems: str) -> set[str]:
    return {f"{s}.{ext}" for s in stems for ext in ("wav", "mp3", "json")}


def hz(data: np.ndarray, rate: int) -> float:
    mono = data if data.ndim == 1 else data[:, 0]
    return np.argmax(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 8 * rate))) / 8


def test_untouched_job_has_no_change(client, data_dir):
    job = done_job(client)
    neutral = {"semitones": {}, "preserve_voice": True}
    assert status(client, job) == {
        "state": "idle", "progress": 1.0, "message": "",
        "applied": neutral, "requested": neutral, "versions": {},
    }  # fmt: skip
    assert not (data_dir / "jobs" / job["id"] / "pitch.json").exists()
    assert "pitch" not in client.get(f"/api/jobs/{job['id']}").json()


def test_real_shift_is_served_everywhere(client, data_dir):
    """Gerçek kitaplıkla: bas (330 Hz) +2 kayar, davul (220 Hz) aynı kalır."""
    job = done_job(client)
    url = f"/api/jobs/{job['id']}"
    before = client.get(f"{url}/stems/bass/audio").content
    found = applied(client, job, {"vocals": 2, "bass": 2})
    assert found["versions"] == {"vocals": "p200f", "bass": "p200"}

    def tone(content: bytes) -> tuple[float, int]:
        data, rate = sf.read(io.BytesIO(content), always_2d=True)
        return hz(data, rate), len(data)

    note = 330 * 2 ** (2 / 12)
    shifted = client.get(f"{url}/stems/bass/audio", params={"v": "p200"})
    assert tone(shifted.content)[0] == pytest.approx(note, abs=1)
    assert client.get(f"{url}/stems/bass/audio").content == shifted.content
    assert client.get(f"{url}/stems/bass/audio", params={"v": "0"}).content == before
    got = tone(client.get(f"{url}/stems/bass/download").content)
    assert got == (pytest.approx(note, abs=1), 44100)
    got = tone(client.get(f"{url}/stems/bass/download", params={"pitch": False}).content)
    assert got[0] == pytest.approx(330, abs=1)
    assert tone(client.get(f"{url}/stems/drums/download").content)[0] == pytest.approx(220, abs=1)

    folder = data_dir / "jobs" / job["id"]
    original, rendered = (sf.info(folder / p) for p in ("stems/bass.wav", "pitch/bass.p200.wav"))
    for name in ("frames", "samplerate", "channels", "subtype"):
        assert getattr(original, name) == getattr(rendered, name)
    peaks = client.get(f"{url}/stems/bass/peaks", params={"points": 40}).json()["peaks"]
    assert len(peaks) == 40 and max(peaks) == pytest.approx(0.1, abs=0.02)


def test_browser_cannot_keep_a_stale_answer(client, fake):
    job = done_job(client)
    url = f"/api/jobs/{job['id']}/stems/bass/audio"
    assert client.get(url).headers["cache-control"] == "private, max-age=3600"
    applied(client, job, {"bass": 1.5})
    assert client.get(url).headers["cache-control"] == "no-store"
    named = client.get(url, params={"v": "p150"})
    assert named.headers["cache-control"] == "private, max-age=3600"
    # Geçerli olmayan sürümün adresi başka sesle yanıtlanmaz.
    assert client.get(url, params={"v": "p200"}).status_code == 404
    assert client.get(url, params={"v": "../../x"}).status_code in (404, 422)
    applied(client, job, {})
    assert client.get(url, params={"v": "p150"}).status_code == 404
    assert client.get(url).headers["cache-control"] == "private, max-age=3600"


def test_formants_only_for_the_vocal_family(client, fake):
    job = done_job(client, split_vocals=True)
    everyone = {"vocals": 2, "lead_vocals": 3, "backing_vocals": -1, "bass": 2}
    found = applied(client, job, everyone)
    assert sorted(fake.calls) == [(-1, True), (2, False), (2, True), (3, True)]
    assert found["versions"]["backing_vocals"] == "m100f"
    fake.calls.clear()
    applied(client, job, everyone, preserve_voice=False)  # bas yeniden üretilmez
    assert sorted(fake.calls) == [(-1, False), (2, False), (3, False)]


def test_only_missing_channels_are_rendered_and_old_files_go(client, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 2, "guitar": 2})
    assert files(data_dir, job) == three("bass.p200", "guitar.p200")
    fake.calls.clear()
    found = applied(client, job, {"bass": 2, "guitar": 3, "piano": 0})
    assert fake.calls == [(3, False)]
    assert found["applied"]["semitones"] == {"bass": 2, "guitar": 3}
    assert files(data_dir, job) == three("bass.p200", "guitar.p300")
    fake.calls.clear()
    assert put(client, job, {})["state"] == "idle"  # sıfırlama beklemez
    assert not fake.calls and not files(data_dir, job)


def test_silent_channels_are_skipped(client, engine, fake):
    engine.empty = {"piano"}
    job = done_job(client)
    found = applied(client, job, {"piano": 2, "bass": 2})
    assert len(fake.calls) == 1 and found["versions"] == {"bass": "p200"}
    assert found["applied"]["semitones"] == {"piano": 2, "bass": 2}


@pytest.mark.parametrize(
    ("semitones", "text"),
    [
        ({"kick": 1}, "Bu işte olmayan kanal: Kick"),
        ({"bass": 12.5}, "Bas: ton değişikliği -12 ile +12"),
        ({"bass": -13}, "-12 ile +12"),
        ({"bass": "çok"}, "Geçersiz değer"),
        ([], "Geçersiz değer"),
    ],
)
def test_invalid_settings(client, semitones, text):
    job = done_job(client)
    response = client.put(f"/api/jobs/{job['id']}/pitch", json={"semitones": semitones})
    assert response.status_code == 422
    assert text in response.json()["detail"]
    raw = client.put(
        f"/api/jobs/{job['id']}/pitch",
        content='{"semitones": {"bass": NaN}}',
        headers={"content-type": "application/json"},
    )
    assert raw.status_code == 422


def test_unfinished_or_unknown_job(client, engine):
    engine.gate = threading.Event()
    job = upload(client).json()
    assert client.get(f"/api/jobs/{job['id']}/pitch").status_code == 409
    assert client.put(f"/api/jobs/{job['id']}/pitch", json={}).status_code == 409
    engine.gate.set()
    assert client.get("/api/jobs/000000000000/pitch").status_code == 404


def test_old_audio_plays_until_everything_is_ready(client, fake):
    job = done_job(client)
    applied(client, job, {"bass": 1})
    fake.gate.clear()
    found = put(client, job, {"bass": 4, "guitar": 4})
    assert found["state"] == "rendering" and found["progress"] < 1
    assert "0/2 kanal" in found["message"]
    assert found["applied"]["semitones"] == {"bass": 1}
    assert found["requested"]["semitones"] == {"bass": 4, "guitar": 4}
    assert found["versions"] == {"bass": "p100"}
    url = f"/api/jobs/{job['id']}/stems/bass/audio"
    assert client.get(url, params={"v": "p100"}).status_code == 200
    assert client.app.state.is_busy() is True
    fake.gate.set()
    assert settled(client, job)["versions"] == {"bass": "p400", "guitar": "p400"}
    assert client.app.state.is_busy() is False


def test_new_setting_replaces_a_running_one(client, fake, data_dir, monkeypatch):
    monkeypatch.setattr(pitching, "_CORES", 4)  # iki kanal birlikte çalışabilsin
    job = done_job(client)
    fake.gate.clear()
    put(client, job, {"bass": 1, "guitar": 5})
    wait_for(lambda: fake.active == 2)
    put(client, job, {"bass": 2, "guitar": 5})
    fake.gate.set()
    found = settled(client, job)
    assert found["versions"] == {"bass": "p200", "guitar": "p500"}
    assert sorted(c[0] for c in fake.calls) == [1, 2, 5]  # süren gitar yeniden başlatılmadı
    wait_for(lambda: files(data_dir, job) == three("bass.p200", "guitar.p500"))


def test_cancel_keeps_the_current_sound(client, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 1})
    fake.gate.clear()
    put(client, job, {"bass": 2})
    found = client.post(f"/api/jobs/{job['id']}/pitch/cancel").json()
    assert (found["state"], found["requested"]) == ("idle", found["applied"])
    assert found["versions"] == {"bass": "p100"}
    fake.gate.set()
    wait_for(lambda: fake.active == 0 and files(data_dir, job) == three("bass.p100"))
    assert status(client, job)["versions"] == {"bass": "p100"}


def test_same_setting_again_right_after_cancel(client, fake, data_dir):
    job = done_job(client)
    fake.gate.clear()
    put(client, job, {"bass": 2})
    wait_for(lambda: fake.active == 1)
    client.post(f"/api/jobs/{job['id']}/pitch/cancel")
    put(client, job, {"bass": 2})
    fake.gate.set()
    assert settled(client, job)["versions"] == {"bass": "p200"}
    wait_for(lambda: files(data_dir, job) == three("bass.p200"))


def test_deleting_the_job_cancels_and_removes_files(client, fake, data_dir):
    job = done_job(client)
    fake.gate.clear()
    put(client, job, {"bass": 2, "guitar": 2})
    wait_for(lambda: fake.active > 0)
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    fake.gate.set()
    wait_for(lambda: fake.active == 0 and not client.app.state.is_busy())
    time.sleep(0.05)
    assert not (data_dir / "jobs" / job["id"]).exists()
    assert client.put(f"/api/jobs/{job['id']}/pitch", json={}).status_code == 404


def test_parallel_limit_drops_while_separating(client, engine, fake, monkeypatch):
    monkeypatch.setattr(pitching, "_CORES", 4)
    job = done_job(client)
    all_six = dict.fromkeys(("vocals", "drums", "bass", "guitar", "piano", "other"), 1)
    fake.gate.clear()
    put(client, job, all_six)
    wait_for(lambda: fake.active == 3)
    fake.gate.set()
    settled(client, job)
    assert fake.most == 3

    engine.gate = threading.Event()
    other = upload(client).json()
    wait_for(lambda: client.get(f"/api/jobs/{other['id']}").json()["status"] == "running")
    fake.most = 0
    applied(client, job, dict.fromkeys(all_six, 2))
    assert fake.most == 1
    engine.gate.set()


def test_saving_a_finished_separation_does_not_count(client, fake, monkeypatch):
    """İş "done" göründükten sonra kaydı yavaş diske yazılırken kanallar tek tek beklemez."""
    monkeypatch.setattr(pitching, "_CORES", 4)
    saved, real = threading.Event(), JobManager._save

    def slow(self, entry):
        if entry.record.status == "done":
            saved.wait(30)
        real(self, entry)

    monkeypatch.setattr(JobManager, "_save", slow)
    job = done_job(client)
    fake.gate.clear()
    put(client, job, {"bass": 1, "guitar": 1})
    try:
        wait_for(lambda: fake.active == 2, timeout=10)
        assert client.app.state.is_busy() is True
    finally:
        saved.set()


def test_memory_limit(client, fake, monkeypatch):
    monkeypatch.setattr(pitching, "_MEMORY_BUDGET", 1)
    job = done_job(client)
    applied(client, job, {"bass": 1, "guitar": 1, "piano": 1})
    assert fake.most == 1 and len(fake.calls) == 3


def test_failure_is_reported_and_can_be_retried(client, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 1})
    fake.error = RuntimeError("kitaplık yüklenemedi")
    put(client, job, {"bass": 2, "guitar": 2})
    found = settled(client, job)
    assert found["state"] == "error"
    assert "Ton değiştirilemedi" in found["message"] and "kitaplık" in found["message"]
    assert found["versions"] == {"bass": "p100"}
    wait_for(lambda: files(data_dir, job) == three("bass.p100"))
    fake.error = None
    assert applied(client, job, {"bass": 2, "guitar": 2})["message"] == ""


def test_setting_survives_a_restart(engine, data_dir, fake):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        applied(client, job, {"bass": 2}, preserve_voice=False)
    fake.calls.clear()
    with local_client(create_app(engine, data_dir)) as client:
        found = status(client, job)
        assert found["state"] == "idle" and found["versions"] == {"bass": "p200"}
        assert found["applied"] == {"semitones": {"bass": 2}, "preserve_voice": False}
        assert client.get(f"/api/jobs/{job['id']}/stems/bass/audio?v=p200").status_code == 200
        put(client, job, {"bass": 2}, preserve_voice=False)
        assert not fake.calls


def test_interrupted_render_is_reported_not_stuck(engine, data_dir, fake, monkeypatch):
    monkeypatch.setattr(pitching.PitchManager.stop, "__defaults__", (0.1,))
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        applied(client, job, {"bass": 1})
        fake.gate.clear()
        put(client, job, {"bass": 2, "guitar": 2})
        wait_for(lambda: fake.active > 0)
    fake.gate.set()
    wait_for(lambda: fake.active == 0)
    folder = data_dir / "jobs" / job["id"] / "pitch"
    (folder / ".part-0123.wav").write_bytes(b"yarim")  # süreç yazarken öldürülmüş
    (folder / "bass.p200.wav").write_bytes(b"yarim")
    with local_client(create_app(engine, data_dir)) as client:
        found = status(client, job)
        assert found["state"] == "error" and "yarıda kaldı" in found["message"]
        assert found["versions"] == {"bass": "p100"}
        assert found["requested"]["semitones"] == {"bass": 2, "guitar": 2}
        assert files(data_dir, job) == three("bass.p100")
        assert applied(client, job, {"bass": 2, "guitar": 2})["versions"]["bass"] == "p200"


def test_damaged_files_fall_back_to_the_original(engine, data_dir, fake):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        applied(client, job, {"bass": 1})
    (data_dir / "jobs" / job["id"] / "pitch" / "bass.p100.wav").write_bytes(b"RIFF")
    with local_client(create_app(engine, data_dir)) as client:
        found = status(client, job)
        assert found["state"] == "error" and found["versions"] == {}
        assert client.get(f"/api/jobs/{job['id']}/stems/bass/audio").status_code == 200
        assert applied(client, job, {"bass": 1})["versions"] == {"bass": "p100"}
    (data_dir / "jobs" / job["id"] / "pitch.json").write_text("{bozuk", "utf-8")
    with local_client(create_app(engine, data_dir)) as client:
        assert status(client, job)["state"] == "idle"
        assert files(data_dir, job) == set()


def test_locked_old_file_is_removed_later(client, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 1})
    with held_open(data_dir / "jobs" / job["id"] / "pitch" / "bass.p100.mp3"):
        applied(client, job, {"bass": 2})
        assert "bass.p100.mp3" in files(data_dir, job)
    applied(client, job, {"bass": 3})
    assert files(data_dir, job) == three("bass.p300")


@pytest.mark.parametrize("layout", ["separate", "multichannel", "mixdown"])
def test_export_follows_the_setting(client, engine, fake, layout):
    job = done_job(client)
    applied(client, job, {"bass": 10})  # yer tutucu düzeyi 1,1 katına çıkarır
    body = {"stems": ["drums", "bass"], "layout": layout, "format": "wav"}

    def levels(**more) -> list[float]:
        content = client.post(f"/api/jobs/{job['id']}/export", json={**body, **more}).content
        if layout == "separate":
            archive = zipfile.ZipFile(io.BytesIO(content))
            assert sorted(archive.namelist()) == ["şarkı - bass.wav", "şarkı - drums.wav"]
            read = [sf.read(io.BytesIO(archive.read(n)))[0] for n in sorted(archive.namelist())]
            return [float(np.abs(d).max()) for d in read]
        data = sf.read(io.BytesIO(content), always_2d=True)[0]
        return [float(v) for v in np.abs(data).max(axis=0)]

    paths = {s.name: s.path.name for s in (levels(), engine.last_export)[1][0]}
    assert paths == {"drums": "drums.wav", "bass": "bass.p1000.wav"}
    peak = {s.name: s.peak for s in engine.last_export[0]}
    assert peak["bass"] == pytest.approx(0.11, abs=1e-3)
    with_pitch, without = levels(), levels(pitch=False)
    assert {s.name: s.path.name for s in engine.last_export[0]}["bass"] == "bass.wav"
    if layout != "mixdown":
        assert max(with_pitch) == pytest.approx(0.11, abs=1e-3)
        assert max(without) == pytest.approx(0.1, abs=1e-3)
    else:
        assert max(with_pitch) > max(without)


def test_export_to_folder_follows_the_setting(engine, data_dir, tmp_path, fake):
    target = tmp_path / "hedef"
    target.mkdir()
    bridge = FakeBridge()
    bridge.answer = target
    with local_client(create_app(engine, data_dir, desktop=bridge)) as client:
        job = done_job(client)
        applied(client, job, {"bass": 10})
        client.post("/api/system/pick-folder")
        body = {"stems": ["bass"], "folder": str(target)}
        for more, level in (({}, 0.11), ({"pitch": False}, 0.1)):
            response = client.post(f"/api/jobs/{job['id']}/export-to-folder", json={**body, **more})
            name = response.json()["files"][0]
            assert np.abs(sf.read(target / name)[0]).max() == pytest.approx(level, abs=1e-3)


def test_files_stay_while_an_export_reads_them(client, engine, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 1})
    engine.export_gate = threading.Event()
    answers = []
    url = f"/api/jobs/{job['id']}/export"
    thread = threading.Thread(
        target=lambda: answers.append(client.post(url, json={"stems": ["bass"]}))
    )
    thread.start()
    assert engine.export_started.wait(10)
    applied(client, job, {"bass": 2})
    assert three("bass.p100") <= files(data_dir, job)
    engine.export_gate.set()
    thread.join(30)
    assert answers[0].status_code == 200
    assert files(data_dir, job) == three("bass.p200")


def test_mono_source(client):
    job = done_job(client, content=make_wav(0.5, 48000, channels=1))
    applied(client, job, {"bass": -3})
    content = client.get(f"/api/jobs/{job['id']}/stems/bass/download").content
    info = sf.info(io.BytesIO(content))
    assert (info.channels, info.samplerate, info.frames) == (1, 48000, 24000)


def test_failed_save_does_not_leave_the_job_rendering(client, fake, monkeypatch):
    job = done_job(client)

    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pitching.PitchManager, "_write_json", staticmethod(full))
    response = client.put(f"/api/jobs/{job['id']}/pitch", json={"semitones": {"bass": 1}})
    assert response.status_code == 507
    assert status(client, job)["state"] == "error"
    assert not fake.calls


def test_record_is_plain_json(client, fake, data_dir):
    job = done_job(client)
    applied(client, job, {"bass": 0.254})
    record = json.loads((data_dir / "jobs" / job["id"] / "pitch.json").read_text("utf-8"))
    assert record["applied"] == {"semitones": {"bass": 0.25}, "preserve_voice": True}
