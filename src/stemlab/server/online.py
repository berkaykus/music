"""Çevrimiçi kip: arayüz bir siteden gelir, motor bu bilgisayarda çalışır.

``STEMLAB_MODE=online`` ile açılır; varsayılan ``local`` kipinde buradaki hiçbir denetim
devreye girmez. Ayrıntı: docs/CEVRIMICI.md.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, unquote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stemlab import __version__

from .guard import LocalRequestGuard

if TYPE_CHECKING:
    from .permits import MediaSigner, Permit, PermitChecker

log = logging.getLogger("stemlab.server")

# Site ile motor arasındaki arayüzün sürümü. Uyumsuz değişiklikte artırılır; site, kendi
# istediğinden küçük sürümü "motor eski" sayar.
API_LEVEL = 1
ONLINE_PORT = 47615

_JOB = r"/api/jobs/[^/]+"
# Çevrimiçi kipte açık olan yollar. Üçüncü değer doluysa istek bir iş başlatır ve izinde o
# özelliğin bulunması gerekir. Burada olmayan her yol kapalıdır: klasör seçme ve açma,
# klasöre yazma, ekran kartı paketi kurma ve ileride eklenip buraya yazılmayanlar.
ROUTES: tuple[tuple[str, str, str | None], ...] = (
    ("GET", r"/api/(health|presets|system|jobs)", None),
    ("POST", r"/api/jobs", "separate"),
    ("GET", _JOB, None),
    ("DELETE", _JOB, None),
    ("POST", rf"{_JOB}/cancel", None),
    ("GET", rf"{_JOB}/events", None),
    ("GET", rf"{_JOB}/source/(audio|peaks)", None),
    ("GET", rf"{_JOB}/stems/[^/]+/(audio|peaks|download)", None),
    ("POST", rf"{_JOB}/export", None),
    ("GET", rf"{_JOB}/pitch", None),
    ("PUT", rf"{_JOB}/pitch", "pitch"),
    ("POST", rf"{_JOB}/pitch/cancel", None),
    ("GET", rf"{_JOB}/notes", None),
    ("POST", rf"{_JOB}/notes", "notes"),
    ("POST", rf"{_JOB}/notes/cancel", None),
    ("PUT", rf"{_JOB}/notes/chords", None),
    ("GET", rf"{_JOB}/notes/(tab|zip|files/[^/]+)", None),
    ("POST", r"/api/media-url", None),
)
# Ayrıca kendi özelliğini isteyen ön ayarlar. Yeni bir ön ayar eklenirse buraya da bakılmalı.
PRESET_FEATURES = {"studio": "studio"}
FEATURES = ("separate", "studio", "notes", "pitch")
# İmzalı adres verilebilen yollar: yalnızca dosya ve olay akışı okumaları.
_MEDIA = re.compile(
    rf"{_JOB}/(events|source/audio|stems/[^/]+/(audio|download)|notes/(zip|files/[^/]+))"
)

_EXPOSED = "Content-Disposition, Content-Length, Content-Range, Accept-Ranges, X-Stemlab-Warnings"
_ORIGIN_RE = re.compile(
    r"https://[a-z0-9.-]+(:[0-9]{1,5})?|http://(localhost|127\.0\.0\.1)(:[0-9]{1,5})?"
)


class OnlineConfigError(ValueError):
    """Çevrimiçi kipin ayarları eksik ya da yanlış; motor başlatılmaz."""


@dataclass(frozen=True)
class OnlineConfig:
    origins: frozenset[str]
    public_keys: tuple[str, ...]


def is_online() -> bool:
    mode = (os.environ.get("STEMLAB_MODE") or "local").strip().lower()
    if mode not in ("local", "online"):
        raise OnlineConfigError(f"STEMLAB_MODE 'local' ya da 'online' olmalı: {mode!r}")
    return mode == "online"


def _listed(name: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in os.environ.get(name, "").split(",") if v.strip())


def load_config(bind_host: str) -> OnlineConfig | None:
    """Yerel kipte ``None``. Ayar eksikse motor korumasız açılmak yerine hiç açılmaz."""
    if not is_online():
        return None
    if not is_loopback(bind_host):
        raise OnlineConfigError(
            f"Çevrimiçi kipte motor yalnızca 127.0.0.1 adresini dinler; '{bind_host}' kullanılamaz."
        )
    origins = _listed("STEMLAB_SITE_ORIGINS")
    for origin in origins:
        if not _ORIGIN_RE.fullmatch(origin):
            raise OnlineConfigError(
                f"STEMLAB_SITE_ORIGINS içindeki '{origin}' geçersiz. Örnek: https://ornek.com "
                "(küçük harf, sonda / yok; http yalnızca localhost için)."
            )
    keys = _listed("STEMLAB_PERMIT_PUBLIC_KEY")
    if not origins or not keys:
        raise OnlineConfigError(
            "Çevrimiçi kip için STEMLAB_SITE_ORIGINS ve STEMLAB_PERMIT_PUBLIC_KEY gereklidir."
        )
    return OnlineConfig(frozenset(origins), keys)


def is_loopback(host: str) -> bool:
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def installation_id(data: Path) -> str:
    """Bu kurulumun rastgele kimliği; ilk açılışta yazılır, izinler ona verilir."""
    path = data / "kurulum-kimligi.txt"
    try:
        known = path.read_text("ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        known = ""
    if re.fullmatch(r"[0-9a-f]{32}", known):
        return known
    fresh = uuid.uuid4().hex
    data.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(f".{fresh[:8]}.tmp")
    draft.write_text(fresh, "ascii")
    os.replace(draft, path)
    return fresh


def refusal(code: str, message: str, status: int, **extra: str) -> JSONResponse:
    return JSONResponse({"detail": message, "code": code, **extra}, status_code=status)


def _plan_refusal(feature: str) -> JSONResponse:
    message = "Bu işlem paketinizde yok."
    return refusal("feature_not_in_plan", message, 403, feature=feature)


class PresetNotInPlan(Exception):
    def __init__(self, feature: str) -> None:
        super().__init__(feature)
        self.feature = feature


def require_preset(request: Request, preset: str) -> None:
    """Ön ayar ancak gövde okununca bilinir; bu yüzden uç noktada denetlenir."""
    permit: Permit | None = getattr(request.state, "permit", None)
    feature = PRESET_FEATURES.get(preset)
    if permit is not None and feature and feature not in permit.features:
        raise PresetNotInPlan(feature)


class OnlineGuard(LocalRequestGuard):
    """Çevrimiçi kipte her isteğin geçtiği denetim: Host, kaynak site, yol ve izin.

    ``Origin`` taşımayan istek yalnızca motorun imzaladığı bir adresi okuyorsa kabul edilir.
    """

    def __init__(
        self, app: ASGIApp, config: OnlineConfig, checker: PermitChecker, signer: MediaSigner
    ) -> None:
        super().__init__(app, "127.0.0.1")
        self._origins = config.origins
        self._checker = checker
        self._signer = signer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return
        origins = [v.decode("latin-1") for k, v in scope["headers"] if k == b"origin"]
        server = scope.get("server")
        known = len(origins) <= 1 and all(o in self._origins for o in origins)
        if not server or not is_loopback(server[0]) or self._target(scope) is None or not known:
            log.warning("Yabancı adresten gelen istek reddedildi: %r", scope["path"])
            message = (
                "İstek reddedildi: motor yalnızca kendi sitesinden gelen istekleri kabul eder."
            )
            await refusal("origin_not_allowed", message, 403)(scope, receive, send)
            return
        if origins:
            send = _with_cors(send, origins[0])
        if scope["method"] == "OPTIONS" and origins:
            await _preflight(scope)(scope, receive, send)
            return
        await self._serve(scope, receive, send, bool(origins))

    async def _serve(self, scope: Scope, receive: Receive, send: Send, has_origin: bool) -> None:
        # İmza ve yol denetimi, yönlendiricinin de kullandığı çözülmüş yol üzerinden yapılır.
        path, method = scope["path"], scope["method"]
        reading = "GET" if method == "HEAD" else method
        if reading == "GET" and self._signed(scope):
            await self._run(scope, receive, send)
            return
        if not has_origin:
            message = (
                "İstek reddedildi: motor yalnızca kendi sitesinden gelen istekleri kabul eder."
            )
            await refusal("origin_not_allowed", message, 403)(scope, receive, send)
            return
        if reading == "GET" and path == "/api/engine":
            await self._run(scope, receive, send)
            return
        # [^/]+ satır sonunu da kabul eder; yol parametreleriyle aynı davranış.
        rule = next((r for r in ROUTES if r[0] == reading and re.fullmatch(r[1], path)), None)
        if rule is None:
            message = "Bu işlem çevrimiçi kipte kullanılamaz."
            await refusal("not_available_online", message, 404)(scope, receive, send)
            return
        from .permits import PermitError

        give_back: Callable[[], None] | None = None
        try:
            permit = self._checker.check(_bearer(scope))
            feature = rule[2]
            if feature is not None:
                if feature not in permit.features:
                    await _plan_refusal(feature)(scope, receive, send)
                    return
                give_back = self._checker.spend(permit, feature)
        except PermitError as exc:
            await refusal(exc.code, exc.message, exc.status)(scope, receive, send)
            return
        scope.setdefault("state", {})["permit"] = permit
        started = await self._run(scope, receive, send)
        if give_back is not None and not started:  # ör. dosya okunamadı: izin yeniden kullanılır
            give_back()

    def _signed(self, scope: Scope) -> bool:
        tokens = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("t", [])
        path = scope["path"]
        return (
            len(tokens) == 1
            and _MEDIA.fullmatch(path) is not None
            and self._signer.valid(path, tokens[0])
        )

    async def _run(self, scope: Scope, receive: Receive, send: Send) -> bool:
        """Yanıt başarılıysa True. Beklenmeyen hata burada yanıtlanır: uygulamanın en dış
        hata yakalayıcısı CORS başlıklarını taşımaz ve site nedeni göremezdi."""
        status = 0

        async def watch(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, watch)
        except Exception:
            if status:
                raise
            log.exception("Beklenmeyen hata: %s", scope["path"])
            message = "Beklenmeyen bir sunucu hatası oluştu."
            await refusal("internal_error", message, 500)(scope, receive, send)
        return 200 <= status < 300


def _bearer(scope: Scope) -> str:
    from .permits import PermitError

    values = [v.decode("latin-1") for k, v in scope["headers"] if k == b"authorization"]
    scheme, _, token = values[0].partition(" ") if len(values) == 1 else ("", "", "")
    if scheme.lower() != "bearer" or not token.strip():
        raise PermitError("permit_missing", "Bu işlem için siteden oturum açılması gerekir.")
    return token.strip()


def _with_cors(send: Send, origin: str) -> Send:
    headers = (
        (b"access-control-allow-origin", origin.encode("latin-1")),
        (b"access-control-expose-headers", _EXPOSED.encode("ascii")),
        (b"vary", b"Origin"),
    )

    async def wrapped(message: Message) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": [*message.get("headers", ()), *headers]}
        await send(message)

    return wrapped


def _preflight(scope: Scope) -> Response:
    headers = {
        "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE",
        "Access-Control-Allow-Headers": "authorization, content-type, range",
        "Access-Control-Max-Age": "600",
    }
    if (b"access-control-request-private-network", b"true") in scope["headers"]:
        headers["Access-Control-Allow-Private-Network"] = "true"
    return Response(status_code=204, headers=headers)


class EngineOut(BaseModel):
    name: str = "stemlab"
    version: str
    api: int
    mode: str = "online"
    installation_id: str
    capabilities: list[str]


class MediaUrlIn(BaseModel):
    path: str


class MediaUrlOut(BaseModel):
    url: str
    expires_in: int


def build_online_router(install: str, signer: MediaSigner) -> APIRouter:
    from .permits import MEDIA_LIFETIME

    router = APIRouter()

    @router.get("/api/engine")
    async def engine() -> EngineOut:
        return EngineOut(
            version=__version__,
            api=API_LEVEL,
            installation_id=install,
            capabilities=list(FEATURES),
        )

    @router.post("/api/media-url")
    async def media_url(body: MediaUrlIn) -> MediaUrlOut:
        """``path`` sorgu da taşıyabilir (ör. ``?v=p200``); imza yalnızca yolu kapsar."""
        path, _, query = body.path.partition("?")
        if not _MEDIA.fullmatch(unquote(path)):
            raise HTTPException(422, "Bu adres için imza verilmez.")
        token = signer.sign(unquote(path))
        url = f"{path}?{query}&t={token}" if query else f"{path}?t={token}"
        return MediaUrlOut(url=url, expires_in=MEDIA_LIFETIME)

    return router


def install_online(app, config: OnlineConfig, data: Path) -> None:
    """Uç noktaları, denetimi ve plan hatasının yanıtını uygulamaya ekler."""
    from .permits import MediaSigner, PermitChecker

    try:
        install = installation_id(data)
        checker = PermitChecker(config.public_keys, install)
    except ValueError as exc:
        raise OnlineConfigError(str(exc)) from None
    signer = MediaSigner()
    app.include_router(build_online_router(install, signer))
    app.add_middleware(OnlineGuard, config=config, checker=checker, signer=signer)

    @app.exception_handler(PresetNotInPlan)
    async def preset_not_in_plan(_: Request, exc: PresetNotInPlan) -> JSONResponse:
        return _plan_refusal(exc.feature)
