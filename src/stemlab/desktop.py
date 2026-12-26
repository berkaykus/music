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
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from stemlab import __version__, paths

WINDOW_TITLE = "stemlab"
STATE_FILE = "app.json"


def _redirect_output_if_windowed() -> None:
    """Konsolsuz çalışırken (pythonw / gui-script) çıktıyı günlük dosyasına yazar.

    Böyle çalışırken ``sys.stdout`` ve ``sys.stderr`` None olur; günlük yazan ya da
    ilerleme çubuğu basan kitaplıklar hata verir.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = paths.user_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stream = open(log_dir / "app.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = stream
    sys.stderr = stream


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _health(url: str, timeout: float = 1.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _state_path() -> Path:
    return paths.user_root() / STATE_FILE


def _running_instance() -> str | None:
    """Açık bir uygulama varsa adresini döndürür."""
    try:
        state = json.loads(_state_path().read_text(encoding="utf-8"))
        url = str(state["url"])
    except Exception:  # noqa: BLE001
        return None
    return url if _health(url) else None


def _write_state(url: str) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"url": url, "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, path)


def _clear_state() -> None:
    try:
        _state_path().unlink()
    except OSError:
        pass


class _Server:
    """uvicorn sunucusunu ayrı bir iş parçacığında çalıştırır."""

    def __init__(self, port: int) -> None:
        import uvicorn

        from stemlab.server.app import create_app

        self.url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(
            create_app(),
            host="127.0.0.1",
            port=port,
            log_level="info",
            timeout_graceful_shutdown=3,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="stemlab-server", daemon=True)

    def start(self, timeout: float = 60.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _health(self.url, timeout=0.5):
                return
            if not self._thread.is_alive():
                raise RuntimeError("Sunucu başlatılamadı. Ayrıntı için günlük dosyasına bakın.")
            time.sleep(0.1)
        raise RuntimeError("Sunucu zamanında yanıt vermedi.")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


def _open_window(url: str, self_test: bool) -> bool:
    """Arayüzü pencerede açar; pencere kapanınca döner. Açamazsa False döndürür."""
    try:
        import webview
    except Exception as exc:  # noqa: BLE001  # kitaplık kurulu değil ya da sistem bileşeni eksik
        print(f"Pencere kitaplığı kullanılamıyor ({exc}); tarayıcı açılacak.")
        return False

    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        WINDOW_TITLE, url, width=1360, height=880, min_size=(960, 640), text_select=True
    )
    result: dict[str, object] = {}

    def run_self_test() -> None:
        # Sayfanın gerçekten yüklendiğini doğrular, sonra pencereyi kapatır.
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                title = window.evaluate_js("document.title")
                root = window.evaluate_js("document.getElementById('root')?.childElementCount ?? 0")
                if title and root:
                    result["title"] = title
                    break
                time.sleep(0.5)
        finally:
            window.destroy()

    try:
        if self_test:
            webview.start(run_self_test)
        else:
            webview.start()
    except Exception as exc:  # noqa: BLE001
        print(f"Pencere açılamadı ({exc}); tarayıcı açılacak.")
        return False

    if self_test:
        if "title" not in result:
            raise RuntimeError("Öz sınama: arayüz pencerede yüklenmedi.")
        print(f"Öz sınama başarılı: pencere başlığı '{result['title']}'.")
    return True


def _serve_in_browser(url: str) -> None:
    webbrowser.open(url)
    print(f"stemlab çalışıyor: {url}")
    print("Kapatmak için bu pencerede Ctrl+C tuşlarına basın.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> int:
    _redirect_output_if_windowed()
    parser = argparse.ArgumentParser(prog="stemlab-app", description="stemlab masaüstü uygulaması")
    parser.add_argument("--browser", action="store_true", help="pencere yerine tarayıcıda aç")
    parser.add_argument("--port", type=int, default=0, help="sunucu kapısı (varsayılan: boş bir kapı)")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="pencereyi açıp arayüzün yüklendiğini doğrular ve kapanır (kurulum denetimi)",
    )
    parser.add_argument("--version", action="version", version=f"stemlab {__version__}")
    args = parser.parse_args(argv)

    paths.ensure_tools_on_path()

    existing = None if args.self_test else _running_instance()
    if existing:
        # Uygulama zaten açık: aynı sunucuya bağlan.
        if args.browser or not _open_window(existing, self_test=False):
            webbrowser.open(existing)
        return 0

    server = _Server(args.port or _free_port())
    try:
        server.start()
    except Exception as exc:  # noqa: BLE001
        print(f"Hata: {exc}")
        return 1
    if not args.self_test:
        _write_state(server.url)
    try:
        if args.browser:
            _serve_in_browser(server.url)
        elif not _open_window(server.url, self_test=args.self_test):
            if args.self_test:
                print("Öz sınama: pencere açılamadı.")
                return 1
            _serve_in_browser(server.url)
    except Exception as exc:  # noqa: BLE001
        print(f"Hata: {exc}")
        return 1
    finally:
        if not args.self_test:
            _clear_state()
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
