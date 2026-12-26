"""Önizlemeler, Range, tepe değerleri, indirme ve dışa aktarma."""

from __future__ import annotations

import io
import subprocess
import zipfile

import numpy as np
import pytest
import soundfile as sf
from server_helpers import done_job, make_wav, upload, wait_status
from stub_engine import StubEngine

from stemlab import paths
from stemlab.server import previews


def decode(path) -> np.ndarray:
    cmd = [paths.ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, "<f4")


def assert_tmp_empty(data_dir):
    assert not any((data_dir / "tmp").iterdir())


@pytest.mark.parametrize("rate", [44100, 96000, 22050])
def test_previews_have_identical_length(client, data_dir, rate):
    job = done_job(client, content=make_wav(1.234, rate))
    files = sorted((data_dir / "jobs" / job["id"] / "preview").iterdir())
    assert len(files) == 7
    assert len({f.stat().st_size for f in files}) == 1
    lengths = {len(decode(f)) for f in files}
    assert len(lengths) == 1
    expected = 1.234 * previews._mp3_rate(rate)
    assert abs(lengths.pop() - expected) <= 2


def test_previews_are_aligned_even_if_source_length_differs(tmp_path):
    """Aynı darbe her önizlemede aynı örnekte olmalı; kaynak kısa/uzun da olsa boy eşitlenir."""
    import threading

    rate, frames = 44100, 44100
    files = {}
    for name, extra in (("a", 0), ("b", 0), ("source", 3000), ("short", -3000)):
        data = np.zeros((frames + extra, 2), "float32")
        data[20000:20020] = 0.8
        files[name] = tmp_path / f"{name}.wav"
        sf.write(files[name], data, rate, subtype="FLOAT")
    stems = {"a": files["a"], "b": files["b"], "short": files["short"]}
    failures = previews.build_previews(
        files["source"], stems, tmp_path, threading.Event(), print, StubEngine().peaks
    )
    assert failures == {}
    outputs = sorted((tmp_path / "preview").iterdir())
    assert [p.name for p in outputs] == ["_source.mp3", "a.mp3", "b.mp3", "short.mp3"]
    decoded = [decode(p) for p in outputs]
    assert {len(d) for d in decoded} == {frames}
    assert len({int(np.abs(d).argmax()) for d in decoded}) == 1
    assert abs(int(np.abs(decoded[0]).argmax()) - 20010) <= 15


def test_preview_failure_keeps_stems(client, monkeypatch):
    real = previews.encode_preview

    def flaky(src, dst, *args):
        if dst.stem == "bass":
            raise RuntimeError("bozuk")
        real(src, dst, *args)

    monkeypatch.setattr(previews, "encode_preview", flaky)
    job = done_job(client)
    assert job["result"]["warnings"] == ["Bas için dinleme önizlemesi hazırlanamadı."]
    assert client.get(f"/api/jobs/{job['id']}/stems/bass/audio").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/stems/bass/download").status_code == 200


def test_range_requests(client):
    job = done_job(client)
    for url in (
        f"/api/jobs/{job['id']}/stems/vocals/audio",
        f"/api/jobs/{job['id']}/source/audio",
    ):
        full = client.get(url)
        assert full.status_code == 200
        assert full.headers["content-type"] == "audio/mpeg"
        assert full.headers["accept-ranges"] == "bytes"
        size = len(full.content)
        cases = {
            "bytes=0-99": (0, 100),
            "bytes=100-": (100, size),
            "bytes=-50": (size - 50, size),
            f"bytes=10-{size * 2}": (10, size),
        }
        for header, (start, end) in cases.items():
            part = client.get(url, headers={"Range": header})
            assert part.status_code == 206, header
            assert part.headers["content-range"] == f"bytes {start}-{end - 1}/{size}"
            assert part.headers["content-length"] == str(end - start)
            assert part.content == full.content[start:end]
        beyond = client.get(url, headers={"Range": f"bytes={size}-"})
        assert beyond.status_code == 416
        assert beyond.headers["content-range"] == f"bytes */{size}"


def test_peaks_are_prepared_with_the_job(client, engine, data_dir):
    job = done_job(client, content=make_wav(2.0))
    assert len(engine.peak_calls) == 7  # altı kanal + kaynak, iş biterken
    for path, level in (("stems/vocals", 0.1), ("source", 0.3)):
        base = f"/api/jobs/{job['id']}/{path}/peaks"
        default = client.get(base).json()
        assert set(default) == {"points", "peaks"}
        assert default["points"] == 1200 == len(default["peaks"])
        assert max(default["peaks"]) == pytest.approx(level, abs=0.01)
        for points in (1, 7, 1600, 4800):
            assert len(client.get(f"{base}?points={points}").json()["peaks"]) == points
        assert client.get(f"{base}?points=0").status_code == 422
    assert len(engine.peak_calls) == 7  # istekler dosyayı yeniden okumadı
    assert len(client.get(f"{base}?points=9000").json()["peaks"]) == 9000
    assert_tmp_empty(data_dir)


def test_stored_peaks_match_direct_computation(client, engine, data_dir):
    rng = np.random.default_rng(1)
    buffer = io.BytesIO()
    sf.write(buffer, rng.uniform(-0.9, 0.9, (96000, 2)) * np.linspace(0, 1, 96000)[:, None],
             48000, format="WAV", subtype="FLOAT")  # fmt: skip
    job = done_job(client, content=buffer.getvalue())
    folder = data_dir / "jobs" / job["id"]
    for path, file in (("source", "source.wav"), ("stems/bass", "stems/bass.wav")):
        served = client.get(f"/api/jobs/{job['id']}/{path}/peaks?points=1200").json()["peaks"]
        assert served == pytest.approx(engine.peaks(folder / file, 1200), abs=1e-4)


def test_peaks_of_jobs_without_stored_data(client, data_dir):
    """Bu özellikten önce tamamlanmış işler."""
    job_id = done_job(client)["id"]
    (data_dir / "jobs" / job_id / "peaks.json").unlink()
    for path in ("source", "stems/bass"):
        peaks = client.get(f"/api/jobs/{job_id}/{path}/peaks").json()["peaks"]
        assert len(peaks) == 1200 and max(peaks) > 0.05
    assert_tmp_empty(data_dir)
    (data_dir / "jobs" / job_id / "stems" / "drums.wav").unlink()
    assert client.get(f"/api/jobs/{job_id}/stems/drums/peaks").status_code == 404


def test_stem_name_is_validated(client):
    job_id = done_job(client)["id"]
    for name in ("kick", "_source", "..%2f..%2fjob", "vocals.wav", "%2e%2e"):
        for action in ("audio", "peaks", "download"):
            response = client.get(f"/api/jobs/{job_id}/stems/{name}/{action}")
            assert response.status_code == 404, (name, action)


def test_unfinished_job_has_no_audio(client, engine):
    engine.fail = RuntimeError("x")
    job_id = upload(client).json()["id"]
    wait_status(client, job_id, "error")
    for path in ("source/audio", "source/peaks", "stems/vocals/audio", "stems/vocals/peaks"):
        assert client.get(f"/api/jobs/{job_id}/{path}").status_code == 409
    assert client.post(f"/api/jobs/{job_id}/export", json={}).status_code == 409


def test_download_single_stem(client, engine, data_dir):
    job_id = done_job(client)["id"]
    url = f"/api/jobs/{job_id}/stems/bass/download"
    response = client.get(f"{url}?format=flac&bit_depth=16")
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/flac"
    disposition = response.headers["content-disposition"]
    assert disposition == "attachment; filename*=utf-8''%C5%9Fark%C4%B1%20-%20bass.flac"
    assert sf.info(io.BytesIO(response.content)).frames == 44100
    assert engine.last_export[1].bit_depth == "16"
    assert client.get(url).headers["content-type"] == "audio/wav"
    assert client.get(f"{url}?format=exe").status_code == 422
    assert client.get(f"{url}?sample_rate=12345").status_code == 422
    assert_tmp_empty(data_dir)


def test_export_zip(client, engine, data_dir):
    job_id = done_job(client, split_drums=True)["id"]
    url = f"/api/jobs/{job_id}/export"
    response = client.post(url, json={})  # varsayılan: ana kanallar, alt kanallar hariç
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == 6
        assert "şarkı - vocals.wav" in archive.namelist()
        assert {i.compress_type for i in archive.infolist()} == {zipfile.ZIP_STORED}
    client.post(url, json={"stems": ["kick", "bass", "kick"]})
    assert [(s.name, s.parent) for s in engine.last_export[0]] == [
        ("kick", "drums"),
        ("bass", None),
    ]
    assert_tmp_empty(data_dir)


def test_export_single_multichannel_mixdown(client, engine, data_dir):
    url = f"/api/jobs/{done_job(client)['id']}/export"
    single = client.post(url, json={"stems": ["bass"], "bit_depth": 24})
    assert single.headers["content-type"] == "audio/wav"
    multi = client.post(url, json={"layout": "multichannel", "sample_rate": None})
    assert sf.info(io.BytesIO(multi.content)).channels == 12
    ok = {"layout": "multichannel", "format": "flac", "stems": ["bass", "drums"]}
    assert client.post(url, json=ok).status_code == 200
    mix = client.post(
        url,
        json={
            "layout": "mixdown",
            "stems": ["bass", "vocals"],
            "gains_db": {"bass": -3, "drums": 1},
        },
    )
    assert mix.status_code == 200
    assert engine.last_export[1].gains_db == {"bass": -3.0}
    assert_tmp_empty(data_dir)


def test_a_channel_and_its_parts_are_never_summed_together(client, engine):
    url = f"/api/jobs/{done_job(client, auto_split=True)['id']}/export"
    client.post(url, json={"layout": "mixdown"})  # varsayılan: hiçbir düzeyden alt kanal yok
    assert len(engine.last_export[0]) == 6
    for layout in ("mixdown", "multichannel"):
        # doğrudan parça, iki düzey aşağıdaki parça, ara düzey
        for stems in (["drums", "kick"], ["sax", "bass", "other"], ["wind", "wind_rest"]):
            response = client.post(url, json={"layout": layout, "stems": stems})
            assert response.status_code == 422, (layout, stems)
            assert "iki kez" in response.json()["detail"]
        parts = ["bass", "sax", "wind_rest", "keys", "other_rest"]
        assert client.post(url, json={"layout": layout, "stems": parts}).status_code == 200
    # ayrı dosyalarda ses toplanmaz; ikisi birlikte istenebilir
    assert client.post(url, json={"stems": ["other", "wind", "sax"]}).status_code == 200


IMPOSSIBLE_EXPORTS = [
    {"layout": "multichannel", "format": "mp3"},
    {"layout": "multichannel", "format": "flac"},  # 12 ses kanalı > FLAC sınırı 8
    {"format": "mp3", "sample_rate": 96000},
    {"format": "mp3", "bitrate_kbps": 400},
    {"format": "exe"},
    {"bit_depth": "8"},
    {"sample_rate": 12345},
    {"stems": ["kick"]},
    {"stems": ["../../job"]},
    {"layout": "mixdown", "gains_db": {"vocals": 500}},
    {"layout": "mixdown", "gains_db": {"yok": 0}},
]


def test_impossible_exports(client, data_dir):
    url = f"/api/jobs/{done_job(client)['id']}/export"
    for body in IMPOSSIBLE_EXPORTS:
        response = client.post(url, json=body)
        assert response.status_code == 422, body
        assert isinstance(response.json()["detail"], str)
    assert_tmp_empty(data_dir)


@pytest.mark.parametrize(("error", "status"), [(ValueError("x"), 422), (RuntimeError("x"), 500)])
def test_failed_export_cleans_up(client, engine, data_dir, error, status):
    job_id = done_job(client)["id"]
    engine.export_error = error
    response = client.post(f"/api/jobs/{job_id}/export", json={})
    assert response.status_code == status and response.json()["detail"]
    assert_tmp_empty(data_dir)
