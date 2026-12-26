"""Çalışan sunucuya karşı baştan sona duman sınaması.

Sunucuyu ayrı bir süreçte başlatır, kısa bir ses dosyası yükler, işin bitmesini
bekler, kanalları ve dışa aktarmayı denetler, sonra sunucuyu kapatır.

Kullanım: python scripts/smoke_server.py [--preset fast] [--timeout 900]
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
import zipfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_clip(path: Path, seconds: float, rate: int = 44100) -> None:
    t = np.arange(int(seconds * rate)) / rate
    left = 0.3 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)
    right = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.random.default_rng(0).standard_normal(t.size)
    sf.write(path, np.stack([left, right], axis=1).astype("float32"), rate, subtype="PCM_24")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="balanced")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="stemlab smoke şarkı "))
    clip = work / "Güneşli Gün (deneme).wav"
    make_clip(clip, args.seconds)
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, STEMLAB_DATA=str(work / "veri klasörü"))
    server = subprocess.Popen(
        [sys.executable, "-m", "stemlab.cli", "serve", "--port", str(port)], env=env
    )
    try:
        with httpx.Client(base_url=base, timeout=120) as client:
            deadline = time.monotonic() + 120
            while True:
                try:
                    health = client.get("/api/health").json()
                    break
                except httpx.HTTPError:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("sunucu başlamadı") from None
                    time.sleep(0.5)
            print("health:", json.dumps(health, ensure_ascii=False))
            presets = client.get("/api/presets").json()
            print("presets:", [p["id"] for p in presets])

            with clip.open("rb") as handle:
                response = client.post(
                    "/api/jobs",
                    files={"file": (clip.name, handle, "audio/wav")},
                    data={"options": json.dumps({"preset": args.preset})},
                )
            assert response.status_code == 201, response.text
            job = response.json()
            started = time.monotonic()
            while job["status"] in ("queued", "running"):
                if time.monotonic() - started > args.timeout:
                    raise RuntimeError(f"iş zamanında bitmedi: {job}")
                time.sleep(1.0)
                job = client.get(f"/api/jobs/{job['id']}").json()
            assert job["status"] == "done", job
            names = [stem["name"] for stem in job["stems"]]
            print(f"done in {time.monotonic() - started:.1f}s; stems: {names}; result: {job['result']}")
            assert {"vocals", "drums", "bass", "other"} <= set(names), names
            assert job["result"]["reconstruction_error_db"] < -90, job["result"]

            peaks = client.get(f"/api/jobs/{job['id']}/stems/{names[0]}/peaks", params={"points": 200})
            assert peaks.status_code == 200 and len(peaks.json()["peaks"]) == 200
            preview = client.get(f"/api/jobs/{job['id']}/stems/{names[0]}/audio", headers={"Range": "bytes=0-99"})
            assert preview.status_code == 206 and len(preview.content) == 100, preview.status_code

            export = client.post(
                f"/api/jobs/{job['id']}/export",
                json={"format": "wav", "bit_depth": "24", "layout": "separate"},
                timeout=600,
            )
            assert export.status_code == 200, export.text
            archive = zipfile.ZipFile(io.BytesIO(export.content))
            total = None
            for member in archive.namelist():
                data, _ = sf.read(io.BytesIO(archive.read(member)), dtype="float64")
                total = data if total is None else total + data
            original, _ = sf.read(clip, dtype="float64")
            assert total is not None and total.shape == original.shape, (total.shape, original.shape)
            error = float(np.max(np.abs(total - original)))
            error_db = 20 * np.log10(max(error, 1e-12))
            print(f"export: {archive.namelist()}; kanalların toplamı ile özgün arasındaki fark {error_db:.1f} dBFS")
            assert error_db < -80, error_db

            assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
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
