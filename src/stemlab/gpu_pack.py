"""NVIDIA hızlandırma paketi: PyTorch'un CUDA derlemesini ayrı bir klasöre kurar.

Kurulum programı işlemci (CPU) sürümüyle gelir ve her bilgisayarda çalışır.
NVIDIA ekran kartı olanlar bu paketi sonradan indirir (yaklaşık 2,5 GB). Paket
uygulama klasörüne değil, kullanıcı klasöründeki ``gpu-pack`` altına kurulur.

Klasör düzeni::

    gpu-pack/
        stemlab-gpu-pack.json   işaret dosyası: hangi alt klasör geçerli, hangi sürüm
        p-<kimlik>/             kurulu paket (torch, torchvision)
        tmp-<kimlik>/           süren kurulum (indirme ve açma dosyaları dahil)

Her kurulum yeni bir alt klasöre yapılır ve en sonda işaret dosyası ona çevrilir;
böylece yarıda kalan bir indirme ya da kullanımdaki eski paket yeni kurulumu
engellemez. İşaretin göstermediği klasörler bir sonraki açılışta silinir.

``activate()`` her açılışta, torch içe aktarılmadan önce çağrılır
(``stemlab/__init__.py``) ve paket tamamsa klasörünü ``sys.path`` başına ekler.
``ensure_usable()`` paketin gerçekten çalıştığını ayrı bir süreçte dener; bozuksa
paketi devre dışı bırakır ve program işlemciyle çalışmayı sürdürür.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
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
    installed: bool  # paket tam olarak kurulu mu
    active: bool  # bu süreçte CUDA kullanılabiliyor mu
    needs_restart: bool  # kurulu ama bu süreç paketi yüklemedi → uygulama yeniden başlatılmalı
    broken: bool  # kurulu ama yüklenemedi; program işlemciyle çalışıyor
    cuda_unavailable: bool  # paket yüklü ama ekran kartı kullanılamıyor (ör. sürücü eski)
    version: str | None  # kurulu paketin torch sürümü
    download_mb: int

    def to_dict(self) -> dict:
        return asdict(self)


def pack_dir() -> Path:
    """Paketin kök klasörü (işaret dosyası ve alt klasörler)."""
    return paths.user_root() / "gpu-pack"


def _marker() -> Path:
    return pack_dir() / MARKER


def _read_marker() -> dict | None:
    try:
        data = json.loads(_marker().read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        if data.get("python") != f"{sys.version_info.major}.{sys.version_info.minor}":
            return None  # başka bir Python sürümü için kurulmuş
        if data.get("wanted") != TORCH_VERSION:
            return None  # programın eski bir sürümü için kurulmuş; yeniden kurulmalı
        name = str(data["dir"])
        if not name.startswith("p-") or name != Path(name).name:
            return None
        if not (pack_dir() / name / "torch").is_dir():
            return None
        return {"dir": name, "torch": str(data["torch"])}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def installed_version() -> str | None:
    data = _read_marker()
    return data["torch"] if data else None


def active_dir() -> Path | None:
    """Geçerli paketin klasörü; paket kurulu değilse None."""
    data = _read_marker()
    return pack_dir() / data["dir"] if data else None


def activate() -> bool:
    """Paket tamsa klasörünü içe aktarma yolunun başına ekler. torch'tan önce çağrılmalıdır."""
    if os.environ.get("STEMLAB_NO_GPU_PACK") or "torch" in sys.modules:
        return False
    folder = active_dir()
    if folder is None:
        return False
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    return True


def _loaded_from_pack() -> bool:
    """Bu süreçteki torch paket klasöründen mi yüklendi."""
    torch = sys.modules.get("torch")
    origin = getattr(torch, "__file__", None)
    if not origin:
        return False
    try:
        return Path(origin).resolve().is_relative_to(pack_dir().resolve())
    except OSError:
        return False


_session_problem: str | None = None  # paket bu oturumda yüklenemediyse nedeni


def disable_for_session(reason: str) -> None:
    """Paketi yalnızca bu süreç için devre dışı bırakır; dosyalara ve işarete dokunmaz.

    Denetim geçici bir nedenle de başarısız olabilir (yavaş disk, virüs taraması, dolu
    bellek); 2,6 GB'lık paket bu yüzden silinmez. Kalıcı kaldırma kullanıcının işidir.
    """
    global _session_problem
    _session_problem = reason
    root = str(pack_dir())
    sys.path[:] = [entry for entry in sys.path if not entry.startswith(root)]
    os.environ["STEMLAB_NO_GPU_PACK"] = "1"  # alt süreçler de paketi kullanmasın


def ensure_usable() -> bool:
    """Kurulu paket çalışıyor mu diye ayrı bir süreçte dener; çalışmıyorsa bu oturumda kullanmaz.

    Bozuk bir paket (ör. virüsten koruma bir dosyayı karantinaya aldıysa) programın
    açılmasını engellemesin diye sunucu başlamadan önce çağrılır. torch bu süreçte
    zaten yüklüyse bir şey yapmaz. Paket kullanılabilir durumdaysa True döndürür.
    """
    folder = active_dir()
    if folder is None or os.environ.get("STEMLAB_NO_GPU_PACK"):
        return False
    if "torch" in sys.modules:
        return _loaded_from_pack()
    try:
        _probe_torch(folder)
    except GpuPackError as exc:
        print(f"NVIDIA hızlandırma paketi yüklenemedi; bu oturumda işlemci kullanılacak: {exc}")
        disable_for_session(str(exc))
        return False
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
    # Paket pip ile kurulur; pip'siz ortamlarda (ör. uv ile kurulan geliştirme ortamı)
    # ekran kartı sürümü kurulum sırasında seçilir.
    # Linux'ta CUDA kitaplıkları ayrı paketlerdir; orada ekran kartı sürümü kurulumda seçilir.
    supported = sys.platform == "win32" and importlib.util.find_spec("pip") is not None
    gpu_name = detect_nvidia()
    version = installed_version()
    folder = active_dir()
    if folder is not None and str(folder) in sys.path and "torch" not in sys.modules:
        # Paket bu süreçte etkin ama torch henüz yüklenmedi: durumu bilmek için yükle.
        with contextlib.suppress(Exception):  # bozuk paketi ensure_usable() açılışta ele alır
            import torch  # noqa: F401
    active = _cuda_active()
    loaded = _loaded_from_pack()
    broken = version is not None and _session_problem is not None
    usable_card = version is not None and gpu_name is not None and not active and not broken
    return GpuPackStatus(
        supported=supported,
        nvidia_detected=gpu_name is not None,
        gpu_name=gpu_name,
        installed=version is not None,
        active=active,
        # Bu süreç paketi yüklemediyse (ör. paket bu oturumda kurulduysa) yeniden başlatılmalı.
        needs_restart=usable_card and not loaded,
        cuda_unavailable=usable_card and loaded,
        broken=broken,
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


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        alive = bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        kernel32.CloseHandle(handle)
        return alive
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _staging_in_use(folder: Path) -> bool:
    """Bu kurulum klasörünü hâlâ çalışan bir süreç mi kullanıyor."""
    try:
        return _pid_alive(int((folder / "pid").read_text(encoding="ascii").strip()))
    except (OSError, ValueError):
        return False


def _kill_tree(process: subprocess.Popen) -> None:
    """pip'i ve başlattığı alt süreçleri durdurur."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True, check=False, stdin=subprocess.DEVNULL,
            **paths.subprocess_kwargs(),
        )  # fmt: skip
    process.kill()
    process.wait()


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
    root = pack_dir()
    root.mkdir(parents=True, exist_ok=True)
    for other in root.glob("tmp-*"):
        if _staging_in_use(other):
            raise GpuPackError("NVIDIA hızlandırma paketi şu anda başka bir pencerede kuruluyor.")
        shutil.rmtree(other, ignore_errors=True)

    ident = uuid.uuid4().hex[:8]
    staging = root / f"tmp-{ident}"
    site = staging / "site"
    scratch = staging / "t"  # pip'in indirme ve açma klasörü; iptalde staging ile birlikte silinir
    scratch.mkdir(parents=True)
    (staging / "pid").write_text(str(os.getpid()), encoding="ascii")

    report(0.0, "NVIDIA hızlandırma paketi indiriliyor…")
    command = [
        sys.executable, "-I", "-X", "utf8", "-m", "pip", "install", "--no-deps",
        "--no-warn-script-location", "--disable-pip-version-check", "--no-input",
        "--no-cache-dir", "--progress-bar", "off",
        "--target", str(site), "--index-url", index_url, *specs,
    ]  # fmt: skip
    env = dict(os.environ, TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", env=env, **paths.subprocess_kwargs(),
        )  # fmt: skip
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise GpuPackError(f"Kurulum başlatılamadı: {exc}") from exc

    tail: list[str] = []

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            tail.append(line.rstrip())
            del tail[:-30]

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    # pip indirirken ilerleme bildirmez; kurulum klasörünün (indirilen paket, açılan
    # dosyalar ve hedef) büyümesi izlenir. İndirilen paket en sonda silindiği için
    # en yüksek değer, indirme + açılmış halin toplamına yakındır.
    expected_mb = DOWNLOAD_MB * 2.6
    peak = 0.0
    while process.poll() is None:
        if cancel is not None and cancel.is_set():
            _kill_tree(process)
            shutil.rmtree(staging, ignore_errors=True)
            raise GpuPackCancelled("NVIDIA hızlandırma paketi kurulumu iptal edildi.")
        peak = max(peak, _folder_mb(staging))
        report(min(0.97, peak / expected_mb + 0.01), "NVIDIA hızlandırma paketi indiriliyor…")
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
    try:
        version = _probe_torch(site)
    except GpuPackError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    final = root / f"p-{ident}"
    try:
        _rename_with_retry(site, final)
        _write_marker({"dir": final.name, "torch": version})
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(final, ignore_errors=True)
        raise GpuPackError(f"Kurulan paket yerine taşınamadı: {exc}") from exc
    shutil.rmtree(staging, ignore_errors=True)
    # Eski paket bu süreçte yüklü değilse hemen, yüklüyse bir sonraki açılışta silinir.
    if not _loaded_from_pack():
        _remove_unreferenced()
    report(1.0, "NVIDIA hızlandırma paketi kuruldu. Etkinleşmesi için stemlab'i yeniden başlatın.")


def _rename_with_retry(source: Path, target: Path, attempts: int = 10) -> None:
    """Virüsten koruma yeni dosyaları tararken yeniden adlandırma kısa süre reddedilebilir."""
    import time

    for attempt in range(attempts):
        try:
            os.rename(source, target)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(1.0 + attempt)


def _write_marker(data: dict) -> None:
    data = dict(
        data, python=f"{sys.version_info.major}.{sys.version_info.minor}", wanted=TORCH_VERSION
    )
    temporary = _marker().with_suffix(".json.new")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temporary, _marker())


def _probe_torch(folder: Path) -> str:
    """Paketteki torch'un ayrı bir süreçte içe aktarılabildiğini doğrular; sürümünü döndürür."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import torch, torchvision; "
        "print(torch.__version__)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", code, str(folder)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
            stdin=subprocess.DEVNULL, check=False,
            env=dict(os.environ, STEMLAB_NO_GPU_PACK="1"), **paths.subprocess_kwargs(),
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuPackError(f"Paket denetlenemedi: {exc}") from exc
    lines = (result.stdout or "").strip().splitlines()
    if result.returncode != 0 or not lines:
        detail = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()[-3:]
        raise GpuPackError("Paket çalışmadı:\n" + "\n".join(detail))
    return lines[-1]


def _remove_unreferenced() -> None:
    """İşaret dosyasının göstermediği paket klasörlerini ve biten kurulum kalıntılarını siler."""
    root = pack_dir()
    if not root.is_dir():
        return
    data = _read_marker()
    keep = data["dir"] if data else None
    for entry in root.iterdir():
        if not entry.is_dir() or entry.name == keep:
            continue
        if entry.name.startswith("tmp-") and _staging_in_use(entry):
            continue
        shutil.rmtree(entry, ignore_errors=True)
    if keep is None:
        try:
            root.rmdir()  # yalnızca boşsa
        except OSError:
            pass


def remove() -> None:
    """Paketi kaldırır. Dosyalar bu süreçte kullanılıyorsa silinmeleri sonraki açılışa kalır."""
    try:
        _marker().unlink()  # önce işaret: paket bir daha etkinleşmez
    except OSError:
        pass
    global _session_problem
    _session_problem = None
    if _loaded_from_pack():
        return  # yüklü modüllerin dosyaları silinirse süren ayırma bozulur
    _remove_unreferenced()


def cleanup_leftovers() -> None:
    """Geçerli olmayan paket klasörlerini ve yarım kalmış kurulumları siler.

    Açılışta, torch yüklenmeden önce çağrılır. Başka bir sürecin sürdürdüğü kurulum
    korunur.
    """
    if _loaded_from_pack():
        return
    old = pack_dir().with_name(pack_dir().name + ".tmp")  # eski sürümlerin kurulum klasörü
    shutil.rmtree(old, ignore_errors=True)
    _remove_unreferenced()


def main(argv: list[str] | None = None) -> int:
    """Komut satırı girişi: ``status | install | remove``."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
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
