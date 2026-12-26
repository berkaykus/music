"""Masaüstü uygulamasının öz sınaması (``stemlab --self-test``).

Gerçek pencerede, gerçek sunucuya karşı kısa bir senaryo yürütür: arayüz
yüklenir, kısa bir ses dosyası ayrılır, mikser ekranı açılır, kanallar bir klasöre
dışa aktarılır ve sonuç sayısal olarak denetlenir. Kurulumdan sonra programın o
bilgisayarda gerçekten çalıştığını doğrulamak için kullanılır.

Ortam değişkenleri: ``STEMLAB_SELFTEST_PRESET`` (varsayılan ``fast``),
``STEMLAB_SELFTEST_DIR`` (ekran görüntüsü ve çıktılar için klasör).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

CLIP_NAME = "Öz Sınama Şarkısı (deneme).wav"
# Kendi sunucumuza giden istekler sistemin vekil sunucu (proxy) ayarından geçmemeli.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(url: str, method: str = "GET", body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with _LOCAL.open(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {url} -> {exc.code}: {detail[:300]}") from None
    return json.loads(raw.decode("utf-8")) if raw else {}


def _upload(url: str, path: Path, options: dict) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="options"\r\n\r\n'.encode()
        + json.dumps(options).encode("utf-8")
        + b"\r\n",
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{path.name}"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
        + path.read_bytes()
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    request = urllib.request.Request(f"{url}/api/jobs", data=b"".join(parts), method="POST")
    request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with _LOCAL.open(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"yükleme -> {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
        ) from None


def make_clip(path: Path, seconds: float = 8.0, rate: int = 44100) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    rng = np.random.default_rng(0)
    left = 0.3 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)
    right = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * rng.standard_normal(t.size)
    audio = np.stack([left, right], axis=1).astype("float32")
    sf.write(path, audio, rate, subtype="PCM_24")
    return sf.read(path, dtype="float64")[0]


def _wait_for(window, script: str, what: str, timeout: float = 60.0) -> object:
    deadline = time.monotonic() + timeout
    value = None
    while time.monotonic() < deadline:
        try:
            value = window.evaluate_js(script)
        except Exception as exc:  # noqa: BLE001  # sayfa geçişi sırasında olabilir
            value = f"hata: {exc}"
            time.sleep(0.5)
            continue
        if value:
            return value
        time.sleep(0.5)
    raise RuntimeError(f"zaman aşımı: {what} (son değer: {value!r})")


def _screenshot(target: Path) -> None:
    try:
        from PIL import ImageGrab

        ImageGrab.grab().save(target)
        print(f"ekran görüntüsü: {target}")
    except Exception as exc:  # noqa: BLE001
        print(f"ekran görüntüsü alınamadı: {exc}")


def run(window, url: str, outcome: dict) -> None:
    out_dir = Path(
        os.environ.get("STEMLAB_SELFTEST_DIR") or tempfile.mkdtemp(prefix="stemlab-selftest-")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = os.environ.get("STEMLAB_SELFTEST_PRESET", "fast")

    title = _wait_for(
        window,
        "(document.getElementById('root')?.childElementCount ?? 0) > 0 ? document.title : ''",
        "arayüzün yüklenmesi",
    )
    print(f"1/6 arayüz yüklendi (başlık: {title})")
    agent = window.evaluate_js("navigator.userAgent")
    print(f"    tarayıcı: {agent}")

    system = _request(f"{url}/api/system")
    deadline = time.monotonic() + 180
    while not system.get("ready", True) and time.monotonic() < deadline:
        time.sleep(1.0)  # aygıt arka planda belirlenir (PyTorch yüklenir)
        system = _request(f"{url}/api/system")
    if not system.get("desktop"):
        raise RuntimeError("sunucu masaüstü kipinde değil")
    print(
        f"2/6 sistem: aygıt={system['device']} ({system['device_name']}), "
        f"gpu_pack={json.dumps(system['gpu_pack'], ensure_ascii=False)}"
    )

    clip = out_dir / CLIP_NAME
    original = make_clip(clip)
    job = _upload(url, clip, {"preset": preset, "auto_split": False})
    started = time.monotonic()
    while job["status"] in ("queued", "running"):
        if time.monotonic() - started > 1800:
            raise RuntimeError(f"iş zamanında bitmedi: {job['message']}")
        time.sleep(1.0)
        job = _request(f"{url}/api/jobs/{job['id']}")
    if job["status"] != "done":
        raise RuntimeError(f"iş başarısız: {job['status']} {job.get('error')}")
    names = [stem["name"] for stem in job["stems"]]
    print(
        f"3/6 ayırma bitti ({time.monotonic() - started:.0f} sn, ön ayar {preset}, "
        f"modeller {job['result']['models']}, aygıt {job['result']['device']}): {names}"
    )

    window.evaluate_js(f"window.location.assign('/jobs/{job['id']}')")
    _wait_for(
        window,
        "document.body.innerText.includes('Vokal') && document.body.innerText.includes('Dışa aktar')",
        "mikser ekranı",
    )
    time.sleep(2.0)  # dalga biçimleri çizilsin
    canvases = window.evaluate_js("document.querySelectorAll('canvas').length")
    print(f"4/6 mikser ekranı açıldı (dalga biçimi sayısı: {canvases})")
    _screenshot(out_dir / "mixer.png")

    # Ayarlar paneli: düğmeyle açılır, sürümü ve NVIDIA paketi bölümünü gösterir.
    window.evaluate_js(
        "[...document.querySelectorAll('button')]"
        ".find((b) => b.textContent.trim() === 'Ayarlar')?.click()"
    )
    _wait_for(
        window,
        "document.body.innerText.includes('NVIDIA hızlandırma paketi') && "
        f"document.body.innerText.includes('stemlab {system['version']}')",
        "ayarlar paneli",
        timeout=20,
    )
    time.sleep(1.0)
    _screenshot(out_dir / "settings.png")
    window.evaluate_js(
        "[...document.querySelectorAll('button')]"
        ".find((b) => b.textContent.trim() === 'Kapat')?.click()"
    )
    print("    ayarlar paneli açıldı")

    folder = _request(f"{url}/api/system/pick-folder", "POST", {})["path"]
    if not folder:
        raise RuntimeError("klasör seçilemedi")
    exported = _request(
        f"{url}/api/jobs/{job['id']}/export-to-folder",
        "POST",
        {"format": "wav", "bit_depth": "24", "layout": "separate", "folder": folder},
    )
    files = [Path(exported["folder"]) / name for name in exported["files"]]
    if len(files) != len([s for s in job["stems"] if not s["parent"]]):
        raise RuntimeError(f"beklenmeyen dosya sayısı: {exported['files']}")
    total = sum(sf.read(path, dtype="float64")[0] for path in files)
    if total.shape != original.shape:
        raise RuntimeError(f"uzunluk uyuşmuyor: {total.shape} / {original.shape}")
    error_db = 20 * np.log10(max(float(np.max(np.abs(total - original))), 1e-12))
    if error_db > -80:
        raise RuntimeError(f"kanalların toplamı özgün kayıtla örtüşmüyor: {error_db:.1f} dBFS")
    print(
        f"5/6 klasöre dışa aktarıldı: {exported['files']} "
        f"(toplam ile özgün arasındaki fark {error_db:.1f} dBFS, uyarılar: {exported['warnings']})"
    )

    request = urllib.request.Request(f"{url}/api/jobs/{job['id']}", method="DELETE")
    with _LOCAL.open(request, timeout=60):
        pass
    print("6/6 iş silindi")
    outcome["ok"] = True
