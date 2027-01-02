"""Yalnızca sunucunun kendi adresine gelen istekleri kabul eden ara katman.

Tarayıcıdaki herhangi bir sayfa ``http://127.0.0.1:<kapı>`` adresine istek
gönderebilir. ``Origin`` denetimi başka sitelerin istek göndermesini, ``Host``
denetimi ise alan adını 127.0.0.1'e yönlendiren sitelerin (DNS yeniden bağlama)
yanıtları okumasını önler. Denetim gövde okunmadan, bütün yollara uygulanır.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = logging.getLogger("stemlab.server")

_HOST_RE = re.compile(r"(\[[0-9a-f:.]+\]|[^:\[\]/@\s]+)(?::([0-9]{1,5}))?")
_LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARDS = frozenset({"", "0.0.0.0", "::"})
_DEFAULT_PORTS = {"http": 80, "https": 443}


def _split_host(value: str, default_port: int) -> tuple[str, int] | None:
    match = _HOST_RE.fullmatch(value.strip().lower())
    if match is None:
        return None
    return match[1].strip("[]"), int(match[2] or default_port)


def _split_origin(value: str) -> tuple[str, int] | None:
    scheme, _, rest = value.partition("://")
    if scheme not in _DEFAULT_PORTS:
        return None
    return _split_host(rest, _DEFAULT_PORTS[scheme])


def _canonical_ip(value: str) -> str | None:
    try:
        address = ipaddress.ip_address(value.strip("[]").split("%")[0])
    except ValueError:
        return None
    mapped = getattr(address, "ipv4_mapped", None)
    return str(mapped or address)


class NoFraming:
    """Başka bir sitenin arayüzü çerçeve içinde gösterip tıklama çalmasını önler."""

    _HEADERS = (
        (b"content-security-policy", b"frame-ancestors 'none'"),
        (b"x-frame-options", b"DENY"),
    )

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", ()), *self._HEADERS]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


class LocalRequestGuard:
    """``bind_host`` geri döngü adresi değilse sunucunun dinlediği adresler de kabul edilir."""

    def __init__(self, app: ASGIApp, bind_host: str, allow_dev_origins: bool = False) -> None:
        self.app = app
        self._dev = allow_dev_origins
        host = bind_host.strip().strip("[]").lower()
        address = _canonical_ip(host)
        self._names = set(_LOOPBACK_NAMES)
        if host not in _WILDCARDS:
            self._names.update({host, address or host})
        else:
            name = socket.gethostname().lower()
            self._names.update({name, f"{name}.local"})
        self._network = host in _WILDCARDS or not (
            host == "localhost"
            or (address is not None and ipaddress.ip_address(address).is_loopback)
        )

    def _target(self, scope: Scope) -> tuple[str, int] | None:
        """İsteğin ``Host`` başlığındaki adres; sunucunun kendi adresi değilse None."""
        hosts = [v.decode("latin-1") for k, v in scope["headers"] if k == b"host"]
        server = scope.get("server")
        if len(hosts) != 1 or not server:
            return None
        scheme = "https" if scope.get("scheme") in ("https", "wss") else "http"
        target = _split_host(hosts[0], _DEFAULT_PORTS[scheme])
        if target is None or target[1] != server[1]:
            return None
        name = target[0]
        if name not in self._names:
            # Ağa açık sunucuda, bağlantının gerçekten geldiği yerel adres de geçerlidir.
            address = _canonical_ip(name)
            if not self._network or address is None or address != _canonical_ip(server[0]):
                return None
        return target

    def _allowed(self, scope: Scope) -> bool:
        target = self._target(scope)
        origins = [v.decode("latin-1") for k, v in scope["headers"] if k == b"origin"]
        if target is None or len(origins) > 1:
            return False
        if not origins:
            return True
        origin = _split_origin(origins[0].lower())
        if origin is None:
            return False
        return origin == target or (self._dev and origin[0] in _LOOPBACK_NAMES)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self._allowed(scope):
            await self.app(scope, receive, send)
            return
        log.warning("Yabancı adresten gelen istek reddedildi: %r", scope["path"])
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        detail = "İstek reddedildi: stemlab yalnızca kendi adresinden gelen istekleri kabul eder."
        await JSONResponse({"detail": detail}, status_code=403)(scope, receive, send)
