"""Çalışan sunucuya karşı baştan sona duman sınaması.

Sunucuyu ayrı bir süreçte başlatır, kısa bir ses dosyası yükler, işin bitmesini
bekler, kanalları ve dışa aktarmayı denetler, sonra sunucuyu kapatır. Yalnızca
programla birlikte gelen paketleri kullanır; kurulu programın Python'u ile de çalışır.

Kullanım: python scripts/smoke_server.py [--preset fast] [--timeout 900] [--formats]
Motoru seçmek için STEMLAB_BACKEND ortam değişkeni kullanılır (ör. fake).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from stemlab.selftest import _LOCAL, _request, _upload, make_clip


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fetch(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with _LOCAL.open(request, timeout=900) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def check_formats(base: str, job: dict, work: Path) -> None:
    """Her biçim ve düzen için dışa aktarır ve dosyayı ffprobe ile denetler."""
    from stemlab import paths

    cases = [
        ({"format": "wav", "bit_depth": "16"}, "pcm_s16le"),
        ({"format": "wav", "bit_depth": "24"}, "pcm_s24le"),
        ({"format": "wav", "bit_depth": "32f"}, "pcm_f32le"),
        ({"format": "flac", "bit_depth": "24"}, "flac"),
        ({"format": "aiff", "bit_depth": "24"}, "pcm_s24be"),
        ({"format": "mp3", "bitrate_kbps": 320}, "mp3"),
        ({"format": "m4a", "bitrate_kbps": 256}, "aac"),
        ({"format": "ogg", "bitrate_kbps": 192}, "vorbis"),
        ({"format": "wav", "bit_depth": "24", "layout": "multichannel"}, "pcm_s24le"),
        (
            {"format": "wav", "bit_depth": "24", "layout": "mixdown", "gains_db": {"vocals": -6}},
            "pcm_s24le",
        ),
        ({"format": "wav", "bit_depth": "24", "sample_rate": 48000}, "pcm_s24le"),
    ]
    for extra, codec in cases:
        body = {"layout": "separate", **extra}
        status, headers, data = fetch(f"{base}/api/jobs/{job['id']}/export", "POST", body)
        assert status == 200, (body, status, data[:300])
        if "zip" in headers.get("content-type", headers.get("Content-Type", "")):
            archive = zipfile.ZipFile(io.BytesIO(data))
            count = len(archive.namelist())
            data = archive.read(archive.namelist()[0])
        else:
            count = 1
        target = work / f"probe.{extra['format']}"
        target.write_bytes(data)
        probe = subprocess.run(
            [paths.ffprobe_exe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name,sample_rate,channels", "-of", "json", str(target)],
            capture_output=True, text=True, check=True, **paths.subprocess_kwargs(),
        )  # fmt: skip
        stream = json.loads(probe.stdout)["streams"][0]
        assert stream["codec_name"] == codec, (body, stream)
        expected_rate = str(extra.get("sample_rate", job["source"]["sample_rate"]))
        assert stream["sample_rate"] == expected_rate, (body, stream)
        expected_channels = 12 if extra.get("layout") == "multichannel" else 2
        assert stream["channels"] == expected_channels, (body, stream)
        print(f"  {body} -> {count} dosya, {stream}")


def check_pitch(base: str, job: dict, main: list[str], original: np.ndarray) -> None:
    """Davul dışındaki kanalları 2 yarım ton kaydırır; dinlenen ve dışa aktarılan sesi denetler."""
    url = f"{base}/api/jobs/{job['id']}"
    wanted = {name: 2.0 for name in main if name != "drums"}
    started = time.monotonic()
    status, _, data = fetch(f"{url}/pitch", "PUT", {"semitones": wanted})
    assert status == 200, data[:300]
    state = json.loads(data)
    while state["state"] == "rendering":
        if time.monotonic() - started > 600:
            raise RuntimeError(f"ton değişikliği zamanında bitmedi: {state}")
        time.sleep(0.5)
        state = _request(f"{url}/pitch")
    assert state["state"] == "idle", state
    assert state["applied"]["semitones"] == wanted, state
    versions = state["versions"]
    assert versions and "drums" not in versions, versions
    name = next(iter(versions))
    status, _, part = fetch(
        f"{url}/stems/{name}/audio?v={versions[name]}", headers={"Range": "bytes=0-99"}
    )
    assert status == 206 and len(part) == 100, status

    def exported(pitch: bool) -> float:
        body = {"format": "wav", "bit_depth": "24", "stems": main, "pitch": pitch}
        status, _, data = fetch(f"{url}/export", "POST", body)
        assert status == 200, data[:300]
        archive = zipfile.ZipFile(io.BytesIO(data))
        total = sum(
            sf.read(io.BytesIO(archive.read(m)), dtype="float64")[0] for m in archive.namelist()
        )
        assert total.shape == original.shape, (total.shape, original.shape)
        return 20 * np.log10(max(float(np.max(np.abs(total - original))), 1e-12))

    moved, plain = exported(True), exported(False)
    print(
        f"ton: {len(versions)} kanal {time.monotonic() - started:.1f} sn'de kaydırıldı; özgünle fark "
        f"ton değişikliğiyle {moved:.1f} dBFS, onsuz {plain:.1f} dBFS"
    )
    assert plain < -80 < -40 < moved, (plain, moved)
    status, _, data = fetch(f"{url}/pitch", "PUT", {"semitones": {}})
    assert status == 200 and not json.loads(data)["versions"], data[:300]


def check_notes(base: str, job: dict) -> None:
    """Notaları çıkarır; özeti, bir dosyayı ve ZIP'i denetler. Kısa yapay seste nota
    içeriğinin anlamı yoktur, yalnız akış sınanır."""
    url = f"{base}/api/jobs/{job['id']}/notes"
    started = time.monotonic()
    status, _, data = fetch(url, "POST")
    assert status == 200, data[:300]
    state = json.loads(data)
    while state["state"] == "running":
        if time.monotonic() - started > 600:
            raise RuntimeError(f"nota çıkarma zamanında bitmedi: {state}")
        time.sleep(0.5)
        state = _request(url)
    assert state["state"] == "ready", state
    summary = state["summary"]
    names = [file["name"] for file in summary["files"]]
    for file in summary["files"]:
        status, _, data = fetch(f"{url}/files/{urllib.parse.quote(file['name'])}")
        assert status == 200 and len(data) == file["bytes"], (status, data[:300])
        assert file["kind"] != "midi" or data.startswith(b"MThd"), data[:20]
    status, _, data = fetch(f"{url}/zip")
    assert status == 200 and zipfile.ZipFile(io.BytesIO(data)).namelist() == names, status
    print(
        f"nota: {time.monotonic() - started:.1f} sn; {summary['key']['name']}, "
        f"{summary['tempo']:.1f} vuruş/dk, {len(names)} dosya"
    )


def main() -> int:
    # Çıktı başka bir programa aktarılırken Windows'un eski kod sayfası Türkçe harfleri yazamaz.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="balanced")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument(
        "--formats", action="store_true", help="tüm dışa aktarma biçimlerini de denetle"
    )
    parser.add_argument(
        "--auto", action="store_true", help="bulunan enstrümanları alt kanallara da böl"
    )
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="stemlab smoke şarkı "))
    clip = work / "Güneşli Gün (deneme).wav"
    original = make_clip(clip, args.seconds)
    # Gerçek kayıt gibi sönerek bitsin; tam düzeyde kesilen ses, nota çıkarmada son anda
    # sahte bir vuruş oluşturur.
    fade = min(len(original), 22050)
    original[-fade:] *= np.linspace(1, 0, fade)[:, None]
    sf.write(clip, original, 44100, subtype="PCM_24")
    original = sf.read(clip, dtype="float64")[0]
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, STEMLAB_DATA=str(work / "veri klasörü"))
    command = [sys.executable, "-m", "stemlab.cli", "serve", "--port", str(port)]
    if sys.flags.isolated:
        command[1:1] = ["-I", "-X", "utf8"]
    server = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                health = _request(f"{base}/api/health", timeout=2)
                break
            except (OSError, RuntimeError):
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("sunucu başlamadı") from None
                time.sleep(0.5)
        print("health:", json.dumps(health, ensure_ascii=False))
        print("presets:", [p["id"] for p in _request(f"{base}/api/presets")])

        job = _upload(base, clip, {"preset": args.preset, "auto_split": args.auto})
        started = time.monotonic()
        last = ""
        while job["status"] in ("queued", "running"):
            if time.monotonic() - started > args.timeout:
                raise RuntimeError(f"iş zamanında bitmedi: {job}")
            time.sleep(1.0)
            job = _request(f"{base}/api/jobs/{job['id']}")
            if job["message"] != last:
                last = job["message"]
                print(f"  %{job['progress'] * 100:3.0f} {last}")
        assert job["status"] == "done", job
        names = [stem["name"] for stem in job["stems"]]
        print(f"done in {time.monotonic() - started:.1f}s; stems: {names}; result: {job['result']}")
        assert {"vocals", "drums", "bass", "other"} <= set(names), names
        assert job["result"]["reconstruction_error_db"] < -90, job["result"]

        main = [stem["name"] for stem in job["stems"] if not stem.get("parent")]
        if args.auto:
            print("alt kanallar:", [n for n in names if n not in main])

        peaks = _request(f"{base}/api/jobs/{job['id']}/stems/{names[0]}/peaks?points=200")
        assert len(peaks["peaks"]) == 200
        status, _, part = fetch(
            f"{base}/api/jobs/{job['id']}/stems/{names[0]}/audio", headers={"Range": "bytes=0-99"}
        )
        assert status == 206 and len(part) == 100, status

        status, _, data = fetch(
            f"{base}/api/jobs/{job['id']}/export", "POST",
            {"format": "wav", "bit_depth": "24", "layout": "separate", "stems": main},
        )  # fmt: skip
        assert status == 200, data[:300]
        archive = zipfile.ZipFile(io.BytesIO(data))
        total = sum(
            sf.read(io.BytesIO(archive.read(m)), dtype="float64")[0] for m in archive.namelist()
        )
        assert total.shape == original.shape, (total.shape, original.shape)
        error_db = 20 * np.log10(max(float(np.max(np.abs(total - original))), 1e-12))
        print(
            f"export: {archive.namelist()}; kanalların toplamı ile özgün arasındaki fark {error_db:.1f} dBFS"
        )
        assert error_db < -80, error_db

        if args.formats:
            check_formats(base, job, work)

        check_pitch(base, job, main, original)
        check_notes(base, job)

        status, _, _ = fetch(f"{base}/api/jobs/{job['id']}", "DELETE")
        assert status == 204, status
        print("SMOKE OK")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
