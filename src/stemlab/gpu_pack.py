"""NVIDIA hızlandırma paketi: PyTorch'un CUDA derlemesini ayrı bir klasöre kurar.

Kurulum programı işlemci (CPU) sürümüyle gelir ve her bilgisayarda çalışır.
NVIDIA ekran kartı olanlar bu paketi sonradan indirir (yaklaşık 2,5 GB). Paket
uygulama klasörüne değil, kullanıcı klasöründeki ``gpu-pack`` altına kurulur;
böylece yarıda kalan bir indirme uygulamayı bozmaz ve paketi kaldırmak klasörü
silmekten ibarettir.

``activate()`` her açılışta, torch içe aktarılmadan önce çağrılır
(``stemlab/__init__.py``) ve paket tamamsa klasörünü ``sys.path`` başına ekler.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from . import paths

# uv.lock içindeki gpu ek paketiyle aynı sürümler (CUDA 12.8: GTX 10 – RTX 50 serisi).
TORCH_VERSION = "2.11.0+cu128"
TORCHVISION_VERSION = "0.26.0+cu128"
INDEX_URL = "https://download.pytorch.org/whl/cu128"
DOWNLOAD_MB = 2600
MARKER = "stemlab-gpu-pack.json"

ProgressCallback = Callable[[float, str], None]


class GpuPackError(RuntimeError):
    """Kullanıcıya gösterilecek Türkçe iletiyle kurulum hatası."""


class GpuPackCancelled(GpuPackError):
    pass


@dataclass(frozen=True)
class GpuPackStatus:
    supported: bool  # bu işletim sisteminde paket kurulabilir mi
    nvidia_detected: bool  # sistemde NVIDIA ekran kartı sürücüsü var mı
    gpu_name: str | None
    installed: bool  # paket klasörde tam olarak kurulu mu
    active: bool  # bu süreçte CUDA kullanılabiliyor mu
    needs_restart: bool  # kurulu ama bu süreçte etkin değil → uygulama yeniden başlatılmalı
    version: str | None  # kurulu paketin torch sürümü
    download_mb: int

    def to_dict(self) -> dict:
        return asdict(self)


def pack_dir() -> Path:
    return paths.user_root() / "gpu-pack"


def _marker() -> Path:
    return pack_dir() / MARKER


def installed_version() -> str | None:
    try:
        data = json.loads(_marker().read_text(encoding="utf-8"))
        if data.get("python") != f"{sys.version_info.major}.{sys.version_info.minor}":
            return None  # başka bir Python sürümü için kurulmuş
        return str(data["torch"])
    except (OSError, ValueError, KeyError):
        return None


def activate() -> bool:
    """Paket tamsa klasörünü içe aktarma yolunun başına ekler. torch'tan önce çağrılmalıdır."""
    if os.environ.get("STEMLAB_NO_GPU_PACK") or "torch" in sys.modules:
        return False
    if installed_version() is None:
        return False
    folder = str(pack_dir())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return True


def _nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        candidate = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        )
        if candidate.is_file():
            return str(candidate)
    return None


def detect_nvidia() -> str | None:
    """NVIDIA ekran kartının adını döndürür; kart ya da sürücü yoksa None."""
    exe = _nvidia_smi()
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL, check=False,
            **paths.subprocess_kwargs(),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    name = result.stdout.strip().splitlines()[0].strip() if result.stdout.strip() else ""
    return name or None if result.returncode == 0 else None


def _cuda_active() -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def status() -> GpuPackStatus:
    supported = sys.platform in ("win32", "linux")
    gpu_name = detect_nvidia()
    version = installed_version()
    active = _cuda_active()
    return GpuPackStatus(
        supported=supported,
        nvidia_detected=gpu_name is not None,
        gpu_name=gpu_name,
        installed=version is not None,
        active=active,
        needs_restart=version is not None and gpu_name is not None and not active,
        version=version,
        download_mb=DOWNLOAD_MB,
    )


def _folder_mb(folder: Path) -> float:
    total = 0
    try:
        for root, _dirs, files in os.walk(folder):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    except OSError:
        pass
    return total / 1e6


def install(
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    index_url: str = INDEX_URL,
    requirements: tuple[str, ...] | None = None,
) -> None:
    """Paketi indirir ve kurar. Hata olursa Türkçe iletili ``GpuPackError`` fırlatır."""
    if sys.platform not in ("win32", "linux"):
        raise GpuPackError("NVIDIA hızlandırma paketi bu işletim sisteminde kullanılamaz.")
    report = progress or (lambda fraction, message: None)
    specs = requirements or (f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}")
    target = pack_dir()
    staging = target.with_name(target.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.parent.mkdir(parents=True, exist_ok=True)

    report(0.0, "NVIDIA hızlandırma paketi indiriliyor…")
    command = [
        sys.executable, "-m", "pip", "install", "--no-deps", "--no-warn-script-location",
        "--disable-pip-version-check", "--no-input", "--progress-bar", "off",
        "--target", str(staging), "--index-url", index_url, *specs,
    ]  # fmt: skip
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", env=env, **paths.subprocess_kwargs(),
        )  # fmt: skip
    except OSError as exc:
        raise GpuPackError(f"Kurulum başlatılamadı: {exc}") from exc

    tail: list[str] = []

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            tail.append(line.rstrip())
            del tail[:-30]

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    # pip indirirken ilerleme bildirmez; indirme önbelleği ile hedef klasörün büyümesi izlenir.
    expected_mb = DOWNLOAD_MB * 2.6  # indirilen paket + açılmış hali
    while process.poll() is None:
        if cancel is not None and cancel.is_set():
            process.kill()
            process.wait()
            shutil.rmtree(staging, ignore_errors=True)
            raise GpuPackCancelled("NVIDIA hızlandırma paketi kurulumu iptal edildi.")
        fraction = min(0.97, _folder_mb(staging) / expected_mb + 0.01)
        report(fraction, "NVIDIA hızlandırma paketi indiriliyor ve kuruluyor…")
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    reader.join(timeout=5)
    if process.returncode != 0:
        shutil.rmtree(staging, ignore_errors=True)
        detail = "\n".join(tail[-6:])
        raise GpuPackError(
            "NVIDIA hızlandırma paketi kurulamadı. İnternet bağlantısını ve boş disk alanını "
            f"denetleyip yeniden deneyin.\n{detail}"
        )

    report(0.98, "Kurulum denetleniyor…")
    version = _probe_torch(staging)
    (staging / MARKER).write_text(
        json.dumps(
            {
                "torch": version,
                "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            }
        ),
        encoding="utf-8",
    )
    remove()
    os.replace(staging, target)
    report(1.0, "NVIDIA hızlandırma paketi kuruldu. Etkinleşmesi için stemlab'i yeniden başlatın.")


def _probe_torch(folder: Path) -> str:
    """Kurulan torch'un ayrı bir süreçte içe aktarılabildiğini doğrular; sürümünü döndürür."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import torch, torchvision; "
        "print(torch.__version__)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, str(folder)],
            capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, check=False,
            env=dict(os.environ, STEMLAB_NO_GPU_PACK="1"), **paths.subprocess_kwargs(),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise GpuPackError(f"Kurulan paket denetlenemedi: {exc}") from exc
    if result.returncode != 0:
        shutil.rmtree(folder, ignore_errors=True)
        detail = (result.stderr or result.stdout).strip().splitlines()[-3:]
        raise GpuPackError("Kurulan paket çalışmadı:\n" + "\n".join(detail))
    return result.stdout.strip().splitlines()[-1]


def remove() -> None:
    """Paketi kaldırır. Dosyalar bu süreçte kullanılıyorsa kaldırma bir sonraki açılışa kalır."""
    target = pack_dir()
    if not target.exists():
        return
    try:
        _marker().unlink()  # önce işaret: yarım silinmiş klasör bir daha etkinleşmez
    except OSError:
        pass
    shutil.rmtree(target, ignore_errors=True)


def cleanup_leftovers() -> None:
    """İşareti olmayan (yarım kalmış ya da kaldırılmış) paket klasörünü siler."""
    target = pack_dir()
    if target.exists() and installed_version() is None:
        shutil.rmtree(target, ignore_errors=True)
    shutil.rmtree(target.with_name(target.name + ".tmp"), ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """Komut satırı girişi: ``status | install | remove`` (kurulum programı bunu çağırır)."""
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "status"
    if command == "status":
        print(json.dumps(status().to_dict(), ensure_ascii=False, indent=2))
        return 0
    if command == "remove":
        remove()
        print("NVIDIA hızlandırma paketi kaldırıldı.")
        return 0
    if command == "install":
        last = [-1]

        def show(fraction: float, message: str) -> None:
            step = int(fraction * 20)
            if step != last[0]:
                last[0] = step
                print(f"%{fraction * 100:3.0f}  {message}", flush=True)

        try:
            install(show)
        except GpuPackError as exc:
            print(f"Hata: {exc}")
            return 1
        return 0
    print("Kullanım: status | install | remove")
    return 2
