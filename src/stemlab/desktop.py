"""Masaüstü uygulaması: sunucuyu arka planda başlatır ve arayüzü bir pencerede açar.

Windows'ta pencere, sistemde hazır gelen Edge WebView2 ile açılır (pywebview).
Pencere kitaplığı yoksa ya da ``--browser`` verilirse arayüz varsayılan
tarayıcıda açılır. İkinci kez çalıştırıldığında yeni sunucu başlatmaz, açık
olana bağlanır.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path

from stemlab import __version__, gpu_pack, paths

WINDOW_TITLE = "stemlab"
STATE_FILE = "app.json"
APP_ID = "stemlab.app"  # görev çubuğu kimliği; kurulum programındaki kısayolla aynı olmalı
MUTEX_NAME = "stemlab-app-running"  # kurulum programı açık uygulamayı bununla algılar
MAX_LOG_BYTES = 5_000_000
# Sabit kapı: arayüzün tarayıcı deposu (mikser ayarları) adrese bağlıdır; kapı her
# açılışta değişirse ayarlar kaybolur. Doluysa boş bir kapıya düşülür.
DEFAULT_PORT = 47815


def _redirect_output_if_windowed() -> None:
    """Konsolsuz çalışırken (pythonw / gui-script) çıktıyı günlük dosyasına yazar.

    Böyle çalışırken ``sys.stdout`` ve ``sys.stderr`` None olur; günlük yazan ya da
    ilerleme çubuğu basan kitaplıklar hata verir.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = paths.user_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"
    try:
        if log_file.stat().st_size > MAX_LOG_BYTES:  # eski günlüğü bir kez sakla
            os.replace(log_file, log_dir / "app.old.log")
    except OSError:
        pass
    stream = open(log_file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = stream
    sys.stderr = stream


def _pick_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return int(sock.getsockname()[1])
    raise RuntimeError("Boş bir ağ kapısı bulunamadı.")


# Kendi sunucumuza giden istekler sistemin vekil sunucu (proxy) ayarından geçmemeli.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _confirm_close(is_busy: Callable[[], bool]) -> bool:
    """İş sürerken pencere kapatılırsa onay ister. Kapatılabilirse True döndürür."""
    try:
        busy = bool(is_busy())
    except Exception as exc:  # noqa: BLE001
        print(f"Süren iş olup olmadığı öğrenilemedi: {exc}")
        busy = True  # emin değilsek sor
    if sys.platform != "win32" or not busy:
        return True
    import ctypes

    mb_yesno, mb_icon_warning, mb_default_no, id_yes = 0x4, 0x30, 0x100, 6
    answer = ctypes.windll.user32.MessageBoxW(  # type: ignore[attr-defined]
        0,
        "Süren bir iş var (ayırma, dışa aktarma ya da indirme). stemlab kapatılırsa "
        "bu iş yarıda kalır.\n\nYine de kapatılsın mı?",
        WINDOW_TITLE,
        mb_yesno | mb_icon_warning | mb_default_no,
    )
    return answer == id_yes


def _health(url: str, timeout: float = 1.0) -> dict | None:
    try:
        with _LOCAL.open(f"{url}/api/health", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _state_path() -> Path:
    return paths.user_root() / STATE_FILE


def _running_instance() -> dict | None:
    """Açık bir uygulama varsa durum kaydını (``url``, ``hwnd``) döndürür."""
    try:
        state = json.loads(_state_path().read_text(encoding="utf-8"))
        url = str(state["url"])
    except Exception:  # noqa: BLE001
        return None
    return state if _health(url, timeout=3.0) else None


def _write_state(url: str, hwnd: int | None = None) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"url": url, "pid": os.getpid(), "hwnd": hwnd}), encoding="utf-8")
    os.replace(tmp, path)


def _clear_state() -> None:
    try:
        _state_path().unlink()
    except OSError:
        pass


def _message_box(text: str, *, error: bool = False) -> None:
    """Windows'ta ileti kutusu gösterir; diğer sistemlerde çıktıya yazar."""
    print(text)
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, text, WINDOW_TITLE, 0x10 if error else 0x40)  # type: ignore[attr-defined]


def _set_app_id() -> None:
    """Görev çubuğu kimliği: pencere, kısayolla aynı düğme altında toplanır."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)  # type: ignore[attr-defined]
    except OSError:
        pass


class _InstanceLock:
    """Adlandırılmış kilit: aynı anda tek stemlab çalışır; kurulum programı da buna bakar."""

    def __init__(self) -> None:
        self._handle = None

    def acquire(self) -> bool:
        """Kilidi alır. Başka bir stemlab zaten çalışıyorsa False döndürür."""
        if sys.platform != "win32":
            return True
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
        if handle and ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(handle)
            return False
        self._handle = handle  # süreç boyunca açık kalır
        return True


def _focus_window(hwnd: object) -> bool:
    """Verilen pencereyi öne getirir."""
    if sys.platform != "win32" or not isinstance(hwnd, int) or not hwnd:
        return False
    import ctypes

    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    for function in (user32.IsWindow, user32.IsIconic, user32.ShowWindow):
        function.argtypes = [ctypes.c_void_p] + (
            [ctypes.c_int] if function is user32.ShowWindow else []
        )
    user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
    if not user32.IsWindow(hwnd):
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE: yalnızca simge durumundaysa
    user32.SetForegroundWindow(hwnd)
    return True


def _show_running(state: dict) -> None:
    """Zaten açık olan uygulamayı kullanıcının önüne getirir."""
    if not _focus_window(state.get("hwnd")):
        webbrowser.open(str(state["url"]))


def _wait_for_other_instance(lock: _InstanceLock, timeout: float = 90.0) -> str:
    """Başka bir stemlab açılırken ya da kapanırken bekler.

    ``"shown"``: diğeri hazır oldu ve öne getirildi; ``"acquired"``: diğeri kapandı, kilit
    bizde; ``"timeout"``: süre doldu.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = _running_instance()
        if state:
            _show_running(state)
            return "shown"
        if lock.acquire():
            return "acquired"
        time.sleep(0.5)
    return "timeout"


def _webview2_available() -> bool:
    """Edge WebView2 çalışma zamanı kurulu mu (Windows 11'de hazır gelir)."""
    if sys.platform != "win32":
        return True
    import winreg

    client = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    candidates = [
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + client),
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + client),
        (winreg.HKEY_CURRENT_USER, "Software\\" + client),
    ]
    for root, key in candidates:
        try:
            with winreg.OpenKey(root, key) as handle:
                version, _ = winreg.QueryValueEx(handle, "pv")
                if version and version != "0.0.0.0":
                    return True
        except OSError:
            continue
    return False


def icon_path() -> Path:
    return Path(__file__).resolve().parent / "assets" / "stemlab.ico"


class Bridge:
    """Sunucunun yerel pencereden istediği işler (``types.DesktopBridge``)."""

    def __init__(self, fixed_folder: Path | None = None) -> None:
        self.window = None  # pencere açılınca atanır; açılamazsa None kalır
        self._fixed_folder = fixed_folder  # öz sınamada pencere açmadan döndürülen klasör
        self._dialog_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._fixed_folder is not None or self.window is not None

    def pick_folder(self, initial: Path | None = None) -> Path | None:
        if self._fixed_folder is not None:
            return self._fixed_folder
        if self.window is None:
            return None
        import webview

        kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None)
        if kind is None:
            kind = webview.FOLDER_DIALOG
        directory = str(initial) if initial and initial.is_dir() else ""
        with self._dialog_lock:  # aynı anda tek pencere
            chosen = self.window.create_file_dialog(kind, directory=directory)
        if not chosen:
            return None
        first = chosen[0] if isinstance(chosen, (list, tuple)) else chosen
        return Path(str(first))

    def open_folder(self, path: Path) -> None:
        if sys.platform == "win32":
            os.startfile(str(path))
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(path)], stdin=subprocess.DEVNULL)


class _Server:
    """uvicorn sunucusunu ayrı bir iş parçacığında çalıştırır."""

    def __init__(self, port: int, bridge: Bridge | None) -> None:
        import uvicorn

        from stemlab.server.app import create_app

        self.url = f"http://127.0.0.1:{port}"
        self.app = create_app(desktop=bridge)
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=port,
            log_level="info",
            timeout_graceful_shutdown=3,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="stemlab-server", daemon=True)

    def start(self, timeout: float = 90.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _health(self.url, timeout=0.5):
                return
            if not self._thread.is_alive():
                raise RuntimeError("Sunucu başlatılamadı. Ayrıntı için günlük dosyasına bakın.")
            time.sleep(0.1)
        raise RuntimeError("Sunucu zamanında yanıt vermedi.")

    def is_busy(self) -> bool:
        """Süren iş (ayırma, klasöre dışa aktarma, paket indirme) var mı."""
        return bool(self.app.state.is_busy())

    def stop(self) -> None:
        self._server.should_exit = True
        # Sunucu kapanırken süren NVIDIA paketi kurulumunu durdurmak için 10 sn bekleyebilir.
        self._thread.join(timeout=20)


def _set_window_icon(window: object) -> None:
    """Pencere ve görev çubuğu simgesini ayarlar (Windows)."""
    if sys.platform != "win32" or not icon_path().is_file():
        return
    try:
        from System.Drawing import Icon  # type: ignore[import-not-found]  # pythonnet

        window.native.Icon = Icon(str(icon_path()))  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        print(f"Pencere simgesi ayarlanamadı: {exc}")


def _window_handle(window: object) -> int | None:
    try:
        return int(window.native.Handle.ToInt64())  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None


def _open_window(server: _Server, bridge: Bridge, self_test: bool) -> bool:
    """Arayüzü pencerede açar; pencere kapanınca döner. Açamazsa False döndürür."""
    url = server.url
    if not _webview2_available():
        print("Edge WebView2 çalışma zamanı bulunamadı; tarayıcı açılacak.")
        return False
    try:
        import webview
    except Exception as exc:  # noqa: BLE001  # kitaplık kurulu değil ya da sistem bileşeni eksik
        print(f"Pencere kitaplığı kullanılamıyor ({exc}); tarayıcı açılacak.")
        return False

    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        WINDOW_TITLE, url, width=1360, height=880, min_size=(960, 640), text_select=True
    )
    bridge.window = window
    outcome: dict[str, object] = {}

    def on_closing() -> bool | None:
        # False döndürmek kapanışı iptal eder.
        if self_test or _confirm_close(server.is_busy):
            return None
        return False

    def on_shown() -> None:
        if not self_test:
            _write_state(url, _window_handle(window))  # ikinci açılış bu pencereyi öne getirir

    window.events.closing += on_closing
    window.events.shown += on_shown
    before_show = getattr(window.events, "before_show", None)
    if before_show is not None:
        before_show += lambda: _set_window_icon(window)

    # Mikser ayarları tarayıcı deposunda tutulur; kalıcı olması için özel kip kapatılır.
    storage = paths.user_root() / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    start_options = {"private_mode": False, "storage_path": str(storage)}

    def run_self_test() -> None:
        from stemlab import selftest

        try:
            selftest.run(window, url, outcome)
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            window.destroy()

    try:
        if self_test:
            webview.start(run_self_test, **start_options)
        else:
            webview.start(**start_options)
    except Exception as exc:  # noqa: BLE001
        print(f"Pencere açılamadı ({exc}); tarayıcı açılacak.")
        bridge.window = None  # arayüz tarayıcı indirmesine döner
        return False
    bridge.window = None  # pencere kapandı

    if self_test:
        if "error" in outcome or not outcome.get("ok"):
            raise RuntimeError(f"Öz sınama başarısız: {outcome.get('error', 'tamamlanmadı')}")
        print("Öz sınama başarılı.")
    return True


def _serve_in_browser(url: str) -> None:
    webbrowser.open(url)
    if sys.platform == "win32" and not (sys.__stdout__ and sys.__stdout__.isatty()):
        # Konsolsuz çalışıyor: kapatmanın tek yolu bu ileti kutusu.
        _message_box(f"stemlab tarayıcıda açıldı: {url}\n\nstemlab'i kapatmak için Tamam'a basın.")
        return
    print(f"stemlab çalışıyor: {url}")
    print("Kapatmak için bu pencerede Ctrl+C tuşlarına basın.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> int:
    _redirect_output_if_windowed()
    parser = argparse.ArgumentParser(prog="stemlab", description="stemlab masaüstü uygulaması")
    parser.add_argument("--browser", action="store_true", help="pencere yerine tarayıcıda aç")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"sunucu kapısı (varsayılan: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="pencereyi açar, kısa bir ayırma ve dışa aktarma yapar, sonucu denetler ve kapanır",
    )
    parser.add_argument("--version", action="version", version=f"stemlab {__version__}")
    args = parser.parse_args(argv)

    paths.ensure_tools_on_path()
    _set_app_id()
    lock = _InstanceLock()

    if args.self_test:
        lock.acquire()  # öz sınama açık bir uygulamayla yan yana çalışabilir
    else:
        state = _running_instance()
        if state:
            _show_running(state)  # zaten açık: penceresini öne getir
            return 0
        if not lock.acquire():
            # Başka bir stemlab açılıyor ya da kapanıyor: hazır olmasını bekle.
            outcome = _wait_for_other_instance(lock)
            if outcome == "shown":
                return 0
            if outcome == "timeout":
                _message_box(
                    "stemlab zaten çalışıyor ancak yanıt vermiyor. Biraz bekleyip yeniden "
                    "deneyin; sorun sürerse Görev Yöneticisi'nden stemlab'i kapatın.",
                    error=True,
                )
                return 1

    # Bozuk bir NVIDIA paketi programın açılmasını engellemesin; kalıntıları temizle.
    gpu_pack.cleanup_leftovers()
    gpu_pack.ensure_usable()

    fixed = None
    if args.self_test:
        import tempfile

        fixed = Path(tempfile.mkdtemp(prefix="stemlab öz sınama "))
    # Tarayıcı kipinde yerel pencere yoktur; arayüz olağan indirme yolunu kullanır.
    bridge = Bridge(fixed_folder=fixed)
    try:
        server = _Server(_pick_port(0 if args.self_test else args.port), bridge)
        server.start()
    except Exception as exc:  # noqa: BLE001
        if args.self_test:
            print(f"Hata: {exc}")
        else:
            _message_box(f"stemlab başlatılamadı.\n\n{exc}", error=True)
        return 1
    if not args.self_test:
        _write_state(server.url)
    try:
        if args.browser:
            _serve_in_browser(server.url)
        elif not _open_window(server, bridge, self_test=args.self_test):
            if args.self_test:
                print("Öz sınama: pencere açılamadı.")
                return 1
            _serve_in_browser(server.url)
    except Exception as exc:  # noqa: BLE001
        print(f"Hata: {exc}")
        if not args.self_test:
            _message_box(f"stemlab beklenmedik bir hatayla kapandı.\n\n{exc}", error=True)
        return 1
    finally:
        server.stop()
        if not args.self_test:
            _clear_state()  # sunucu durduktan sonra: bu sırada açılan ikinci kopya bekler
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
