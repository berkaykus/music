"""Nota çıkarma uç noktaları: üretim, özet, dosyalar, iptal, açılış, silme."""

from __future__ import annotations

import io
import json
import sys
import threading
import zipfile

import numpy as np
import pytest
import soundfile as sf
from server_helpers import done_job, local_client, make_wav, upload, wait_for
from test_server_desktop import FakeBridge

from stemlab.server import notes
from stemlab.server.app import create_app
from stemlab.transcribe import Chord, KeyGuess, Note, SongInfo, Transcription

CLI_WARNING = "Davul bölünmemiş. Daha doğru sonuç için ayırmayı --split-drums ile yapın."


class FakeTranscribe:
    """Hızlı yer tutucu: gerçek motorun aşama iletilerini ve dosya adlarını verir."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, set[str]]] = []
        self.gate = threading.Event()
        self.gate.set()
        self.active = self.most = 0
        self.error: BaseException | None = None

    def __call__(self, song, stems, out_dir, progress, **options):
        self.options = options
        self.calls.append((song, set(stems)))
        assert all(path.is_file() for path in stems.values())
        self.active += 1
        self.most = max(self.most, self.active)
        try:
            progress(f"{song}: ton, tempo ve ölçü bulunuyor")
            progress(f"{song}: bas")
            assert self.gate.wait(30)
            progress(f"{song}: davul (parçalarına ayrılmamış)")
            if self.error is not None:
                raise self.error
            out_dir.mkdir()
            files = []
            for name in (
                "bas.mid",
                "bas.musicxml",
                "bas tab.txt",
                "notalar.mid",
                "akorlar.txt",
                "bilgi.txt",
            ):
                files.append(out_dir / f"{song} - {name}")
                files[-1].write_text(f"{name} {len(self.calls)}\n{CLI_WARNING}", "utf-8")
            info = SongInfo(
                tempo=120.0,
                beats=(0.0, 0.5),
                tempo_alternative=60.0,
                tonic=2,
                mode="minor",
                key_score=1.1,
                key_confidence=0.6,
                alternatives=(KeyGuess(2, "major", 0.9), KeyGuess(7, "minor", 0.8)),
                tuning_cents=10.0,
            )
            chords = [
                Chord(0, 1, 2, "min", "min", 5, 0.9, 1.0, 0.9, 0, 2),
                Chord(1, 2, 9, "maj", "sus4", None, 0.8, 0.3, 0.8, 2, 2, 0, 2),
                Chord(2, 2.5, None, beat=4, beats=1, measure=1),
            ]
            notes = {"bas": [Note(0, 0.5, 40)] * 3}
            return Transcription(info, notes, [CLI_WARNING], files, chords=chords)
        finally:
            self.active -= 1


@pytest.fixture
def fake(monkeypatch):
    fake = FakeTranscribe()
    monkeypatch.setattr(notes, "transcribe_stems", fake)
    monkeypatch.setattr(notes.importlib.util, "find_spec", lambda name: name)
    yield fake
    fake.gate.set()


def url(job, path: str = "") -> str:
    return f"/api/jobs/{job['id']}/notes{path}"


def start(client, job, options=None) -> dict:
    response = client.post(url(job), json=options)
    assert response.status_code == 200, response.text
    return response.json()


def settled(client, job) -> dict:
    def check():
        found = client.get(url(job)).json()
        return found if found["state"] != "running" else None

    return wait_for(check)


def ready(client, job) -> dict:
    start(client, job)
    found = settled(client, job)
    assert found["state"] == "ready", found
    return found


def test_summary(client, fake):
    job = done_job(client)
    assert client.get(url(job)).json() == {
        "state": "idle", "progress": 0.0, "message": "", "summary": None,
    }  # fmt: skip
    found = ready(client, job)
    assert (found["progress"], found["message"]) == (1.0, "")
    summary = found["summary"]
    files = summary.pop("files")
    assert [(f["name"], f["part"], f["kind"]) for f in files] == [
        ("şarkı - bas.mid", "bas", "midi"),
        ("şarkı - bas.musicxml", "bas", "musicxml"),
        ("şarkı - bas tab.txt", "bas", "tab"),
        ("şarkı - notalar.mid", None, "midi"),
        ("şarkı - akorlar.txt", None, "chords"),
        ("şarkı - bilgi.txt", None, "info"),
    ]
    assert summary.pop("tuning_hz") == pytest.approx(442.55, abs=0.01)
    warning = summary.pop("warnings")[0]
    assert "--split-drums" not in warning and "yeniden ayırın" in warning
    chords = summary.pop("chords")
    assert chords[1] == {
        "start": 1.0, "end": 2.0, "measure": 0, "beat": 2, "beats": 2,
        "name_tr": "Lasus4", "name_en": "Asus4", "degree": "Vsus4",
        "simple_tr": "La", "simple_en": "A", "simple_degree": "V*",
        "confidence": 0.8, "detail_confidence": 0.3, "sure": False,
    }  # fmt: skip
    assert [(c["name_tr"], c["simple_tr"]) for c in chords] == [
        ("Rem/Fa", "Rem"), ("Lasus4", "La"), ("N", "N"),
    ]  # fmt: skip
    assert summary == {
        "key": {"name": "Re minör", "score": 1.1},
        "key_confidence": 0.6,
        "alternatives": [
            {"name": "Re majör", "score": 0.9},
            {"name": "Sol minör", "score": 0.8},
        ],
        "tempo": 120.0,
        "tempo_alternative": 60.0,
        "tempo_steady": True,
        "meter": "4/4",
        "meter_is_guess": True,
        "measure_starts": [0.0],
        "pickup_beats": 0,
        "tuning_cents": 10.0,
        "parts": [
            {"name": "bas", "count": 3},
            {"name": "vokal", "count": 0},
            {"name": "davul", "count": 0},
        ],
    }
    name, stems = fake.calls[0]
    assert name == "şarkı" and {"vocals", "drums", "bass"} <= stems


def test_downloads(client, fake, data_dir):
    job = done_job(client)
    for path in ("/tab", "/zip", "/files/x.mid"):
        assert client.get(url(job, path)).status_code == 409
    files = ready(client, job)["summary"]["files"]
    types = {
        "midi": "audio/midi",
        "musicxml": "application/vnd.recordare.musicxml+xml",
        "tab": "text/plain; charset=utf-8",
        "chords": "text/plain; charset=utf-8",
        "info": "text/plain; charset=utf-8",
    }
    for file in files:
        response = client.get(url(job, f"/files/{file['name']}"))
        assert response.status_code == 200
        assert response.headers["content-type"] == types[file["kind"]]
        assert "attachment" in response.headers["content-disposition"]
        assert len(response.content) == file["bytes"]
    assert "--split-drums" not in client.get(url(job, "/files/şarkı - bilgi.txt")).text
    tab = client.get(url(job, "/tab"))
    assert tab.text.startswith("bas tab.txt") and tab.headers["content-type"] == types["tab"]
    response = client.get(url(job, "/zip"))
    assert response.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert archive.namelist() == [f["name"] for f in files]
    for wrong in ("yok.mid", "..%2F..%2Fjob.json", "job.json"):
        assert client.get(url(job, f"/files/{wrong}")).status_code == 404
    wait_for(lambda: not list((data_dir / "tmp").iterdir()))


def test_start_is_idempotent_while_running(client, fake):
    job = done_job(client)
    fake.gate.clear()
    start(client, job)
    wait_for(lambda: "Bas" in client.get(url(job)).json()["message"])
    found = start(client, job)
    assert found["state"] == "running" and 0.03 < found["progress"] < 1
    assert client.app.state.is_busy() is True
    fake.gate.set()
    assert settled(client, job)["state"] == "ready"
    assert len(fake.calls) == 1
    assert client.app.state.is_busy() is False


def test_one_song_at_a_time(client, fake):
    first, second = done_job(client), done_job(client)
    fake.gate.clear()
    start(client, first)
    wait_for(lambda: fake.active)
    assert start(client, second)["message"] == "Sırada bekliyor"
    fake.gate.set()
    assert settled(client, first)["state"] == settled(client, second)["state"] == "ready"
    assert fake.most == 1 and len(fake.calls) == 2


def test_cancel_and_start_again(client, fake, data_dir):
    job = done_job(client)
    fake.gate.clear()
    start(client, job)
    wait_for(lambda: fake.active)
    assert client.post(url(job, "/cancel")).json()["state"] == "idle"
    assert client.app.state.is_busy() is False
    start(client, job)
    fake.gate.set()
    assert settled(client, job)["state"] == "ready"
    assert len(fake.calls) == 2
    assert client.get(url(job, "/tab")).text.startswith("bas tab.txt 2")
    assert len(list((data_dir / "jobs" / job["id"] / "notes").iterdir())) == 1


def test_running_again_keeps_the_old_result_until_done(client, fake, data_dir):
    job = done_job(client)
    ready(client, job)
    fake.gate.clear()
    found = start(client, job)
    assert found["state"] == "running" and found["summary"]["key"]["name"] == "Re minör"
    assert client.get(url(job, "/tab")).text.startswith("bas tab.txt 1")
    assert client.post(url(job, "/cancel")).json()["state"] == "ready"
    fake.gate.set()
    ready(client, job)
    assert client.get(url(job, "/tab")).text.startswith("bas tab.txt 3")
    assert len(list((data_dir / "jobs" / job["id"] / "notes").iterdir())) == 1


def test_unfinished_or_unknown_job(client, engine, fake):
    engine.gate = threading.Event()
    job = upload(client).json()
    assert client.get(url(job)).status_code == 409
    assert client.post(url(job)).status_code == 409
    engine.gate.set()
    assert client.post("/api/jobs/000000000000/notes").status_code == 404
    assert not fake.calls


def test_failure_is_reported_and_can_be_retried(client, fake):
    job = done_job(client)
    fake.error = ValueError("Kanalların hepsi boş: şarkı")
    start(client, job)
    found = settled(client, job)
    assert found["state"] == "error" and "Kanalların hepsi boş" in found["message"]
    fake.error = None
    assert ready(client, job)["message"] == ""


def test_missing_library(client, monkeypatch):
    job = done_job(client)
    monkeypatch.setitem(sys.modules, "librosa", None)
    response = client.post(url(job))
    assert response.status_code == 503
    assert "librosa" in response.json()["detail"]
    assert client.get(url(job)).json()["state"] == "idle"


def test_deleting_the_job_removes_everything(client, fake, data_dir):
    job, running = done_job(client), done_job(client)
    ready(client, job)
    fake.gate.clear()
    start(client, running)
    wait_for(lambda: fake.active)
    for each in (job, running):
        assert client.delete(f"/api/jobs/{each['id']}").status_code == 204
    fake.gate.set()
    wait_for(lambda: not fake.active and not list((data_dir / "tmp").iterdir()))
    assert not list((data_dir / "jobs").iterdir())
    assert client.post(url(job)).status_code == 404


def test_result_survives_a_restart(engine, data_dir, fake):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        before = ready(client, job)
    with local_client(create_app(engine, data_dir)) as client:
        assert client.get(url(job)).json() == before
        assert client.get(url(job, "/zip")).status_code == 200
    path = data_dir / "jobs" / job["id"] / "notes.json"
    record = json.loads(path.read_text("utf-8"))
    for name in ("measure_starts", "pickup_beats", "chords"):  # önceki sürümlerin kaydı
        del record["summary"][name]
    path.write_text(json.dumps(record), "utf-8")
    with local_client(create_app(engine, data_dir)) as client:
        old = client.get(url(job)).json()
        assert old["state"] == "ready"
        assert old["summary"]["measure_starts"] == old["summary"]["chords"] == []
    folder = next((data_dir / "jobs" / job["id"] / "notes").iterdir())
    next(folder.glob("*.mid")).unlink()
    with local_client(create_app(engine, data_dir)) as client:
        assert client.get(url(job)).json()["state"] == "idle"


def test_interrupted_run_is_reported(engine, data_dir, fake):
    with local_client(create_app(engine, data_dir)) as client:
        job = done_job(client)
        fake.gate.clear()
        start(client, job)
        wait_for(lambda: fake.active)
        threading.Timer(0.2, fake.gate.set).start()
    record = json.loads((data_dir / "jobs" / job["id"] / "notes.json").read_text("utf-8"))
    assert record["running"] is True
    with local_client(create_app(engine, data_dir)) as client:
        found = client.get(url(job)).json()
        assert found["state"] == "error" and "yarıda kaldı" in found["message"]
        assert client.post(url(job, "/cancel")).json()["state"] == "idle"
        ready(client, job)


def test_to_folder(engine, data_dir, tmp_path, fake):
    target = tmp_path / "hedef"
    target.mkdir()
    bridge = FakeBridge()
    bridge.answer = target
    with local_client(create_app(engine, data_dir, desktop=bridge)) as client:
        job = done_job(client)
        body = {"folder": str(target)}
        assert client.post(url(job, "/to-folder"), json=body).status_code == 403
        client.post("/api/system/pick-folder")
        assert client.post(url(job, "/to-folder"), json=body).status_code == 409
        names = [f["name"] for f in ready(client, job)["summary"]["files"]]
        one = {**body, "files": names[:1]}
        for expected in ([names[0]], ["şarkı - bas (2).mid"]):
            assert client.post(url(job, "/to-folder"), json=one).json()["files"] == expected
        assert len(client.post(url(job, "/to-folder"), json=body).json()["files"]) == 6
        for wrong in (["yok.mid"], []):
            response = client.post(url(job, "/to-folder"), json={**body, "files": wrong})
            assert response.status_code == 404
        assert len(list(target.iterdir())) == 8


def test_real_transcriber(client, data_dir):
    """Yer tutucusuz: motorun aşama adları, dosya adları ve özet alanları gerçekten uyuyor."""
    pytest.importorskip("librosa")
    job = done_job(client, content=make_wav(4.0), split_drums=True, split_vocals=True)
    t = np.arange(4 * 44100) / 44100
    pluck = np.exp(-4 * (t % 0.5)) * np.minimum(1, (t[-1] - t) * 5)  # yarım saniyede bir vuruş
    for path in (data_dir / "jobs" / job["id"] / "stems").glob("*.wav"):
        hz = {"bass": 82.4, "kick": 60, "lead_vocals": 440}.get(path.stem, 220)
        tone = 0.3 * pluck * sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))
        sf.write(path, tone.astype("float32"), 44100, subtype="FLOAT")
    found = ready(client, job)["summary"]
    assert found["key"]["name"].split()[-1] in ("majör", "minör") and found["alternatives"]
    counts = {p["name"]: p["count"] for p in found["parts"]}
    assert set(counts) == {"bas", "vokal", "davul", "gitar", "piyano"}
    assert all(counts.values()), counts
    kinds = {(f["part"], f["kind"]) for f in found["files"]}
    assert {("bas", "midi"), ("bas", "musicxml"), ("bas", "tab"), ("vokal", "midi")} <= kinds
    assert {("gitar", "midi"), ("gitar", "musicxml"), ("gitar", "tab")} <= kinds
    assert {("piyano", "midi"), ("piyano", "musicxml"), (None, "midi"), (None, "info")} <= kinds
    assert "Akort" in client.get(url(job, "/tab")).text
    assert "gitar tabı" in client.get(url(job, "/tab?part=gitar")).text
    assert client.get(url(job, "/tab?part=davul")).status_code == 422
    start(client, job, {"guitar": False, "piano": True})
    parts = {p["name"] for p in settled(client, job)["summary"]["parts"]}
    assert parts == {"bas", "vokal", "davul", "piyano"}
    assert client.get(url(job, "/tab?part=gitar")).status_code == 404


def test_progress_covers_the_long_stages(client, fake):
    """Gitar ve piyano istenince ilerlemenin çoğu onlarındır; indirme iletisi gösterilir."""
    job = done_job(client)
    steps = [("ton", None), ("davul", None), ("gitar", None), ("gitar", 0.5), ("piyano", 0.5)]
    seen, reached, go = [], threading.Semaphore(0), threading.Semaphore(0)

    def slow(song, stems, out_dir, progress, **options):
        for stage, fraction in steps:
            progress(f"{song}: {stage}", fraction)
            if stage == "gitar" and fraction is None:
                progress(f"{song}: model indiriliyor (%20, 99 MB)…")
            reached.release()
            go.acquire()
        return FakeTranscribe.__call__(fake, song, stems, out_dir, progress, **options)

    notes.transcribe_stems, before = slow, notes.transcribe_stems
    try:
        start(client, job)
        for _ in steps:
            assert reached.acquire(timeout=30)
            found = client.get(url(job)).json()
            seen.append((found["message"], round(found["progress"], 2)))
            go.release()
    finally:
        notes.transcribe_stems = before
    assert settled(client, job)["state"] == "ready"
    texts, values = zip(*seen, strict=True)
    assert texts[2] == "Model indiriliyor (%20, 99 MB)…"
    assert texts[3:] == ("Gitar notaları yazılıyor", "Piyano notaları yazılıyor")
    assert list(values) == sorted(values) and values[2:] == (0.14, 0.35, 0.78)


def test_guitar_and_piano_are_optional(client, fake):
    job = done_job(client)
    ready(client, job)
    assert fake.options["guitar"] and fake.options["piano"]
    start(client, job, {"guitar": False})
    settled(client, job)
    assert not fake.options["guitar"] and fake.options["piano"]
    assert fake.options["threads"]() >= 1
    assert client.post(url(job), json={"guitar": "belki"}).status_code == 422
