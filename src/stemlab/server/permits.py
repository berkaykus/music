"""Çevrimiçi kipin izinleri: sitenin imzaladığı kısa ömürlü izin ve motorun kendi adres imzası.

İzin biçimi ``v1.<içerik>.<imza>`` (base64url, dolgusuz). İçerik JSON'dur:
``sub`` hesap, ``plan``, ``features`` izin verilen işler, ``iat`` / ``exp`` saniye,
``jti`` rastgele kimlik, ``aud`` motorun kurulum kimliği. İmza (Ed25519)
``stemlab-permit.v1.<içerik>`` metninin imzasıdır; algoritma sabittir, izinden okunmaz.

``cryptography`` yalnızca çevrimiçi kipte yüklenir: yerel kip bu modülü hiç içeri almaz.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

MAX_LIFETIME = 15 * 60
CLOCK_SKEW = 120  # kullanıcının bilgisayar saati ile sitenin saati arasındaki fark
MEDIA_LIFETIME = 5 * 60
MAX_TOKEN_CHARS = 4096

_BASE64URL = re.compile(r"[A-Za-z0-9_-]+")


class PermitError(Exception):
    """``code`` arayüzün okuduğu sabit addır, ``message`` kullanıcıya gösterilir."""

    def __init__(self, code: str, message: str, status: int = 401) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _invalid() -> PermitError:
    return PermitError("permit_invalid", "İzin geçersiz. Siteden yeniden oturum açın.")


def _decode(text: str) -> bytes:
    if not _BASE64URL.fullmatch(text):
        raise ValueError("base64url değil")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def load_public_keys(values: tuple[str, ...]) -> list[Ed25519PublicKey]:
    """Ham 32 baytlık açık anahtarlar (base64url). Bozuk anahtar açılışta hata verir."""
    keys = []
    for value in values:
        try:
            keys.append(Ed25519PublicKey.from_public_bytes(_decode(value.rstrip("="))))
        except ValueError:  # binascii.Error da ValueError'dır
            raise ValueError(f"Açık anahtar okunamadı: {value[:12]}…") from None
    return keys


@dataclass(frozen=True)
class Permit:
    account: str
    plan: str
    features: frozenset[str]
    expires: float
    id: str


class PermitChecker:
    """İzinleri denetler ve bir işi başlatan iznin ikinci kez kullanılmasını önler."""

    def __init__(
        self,
        keys: tuple[str, ...],
        installation_id: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._keys = load_public_keys(keys)
        self._installation = installation_id
        self._clock = clock
        self._latest_issue = 0.0
        self._spent: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def check(self, token: str) -> Permit:
        claims = self._claims(token)
        sub, plan, features = claims.get("sub"), claims.get("plan"), claims.get("features")
        issued, expires = claims.get("iat"), claims.get("exp")
        jti, audience = claims.get("jti"), claims.get("aud")
        texts = (sub, plan, jti, audience)
        if not all(isinstance(v, str) and v for v in texts) or not isinstance(features, list):
            raise _invalid()
        if not all(isinstance(f, str) for f in features):
            raise _invalid()
        if type(issued) is not int or type(expires) is not int:
            raise _invalid()
        if not 0 < expires - issued <= MAX_LIFETIME:
            raise _invalid()
        if audience != self._installation:
            raise PermitError(
                "permit_wrong_engine", "Bu izin başka bir bilgisayardaki kurulum için verilmiş."
            )
        with self._lock:
            # Saat geri alınırsa daha önce görülen en yeni iznin zamanı esas alınır.
            now = max(self._clock(), self._latest_issue)
            if issued > now + CLOCK_SKEW:
                raise PermitError(
                    "permit_not_yet_valid",
                    "Bilgisayarın saati geri kalmış görünüyor. Tarih ve saati düzeltip "
                    "yeniden deneyin.",
                )
            if now >= expires + CLOCK_SKEW:
                raise PermitError(
                    "permit_expired",
                    "İznin süresi doldu. Sorun yinelenirse bilgisayarın tarih ve saatini "
                    "denetleyin.",
                )
            self._latest_issue = max(self._latest_issue, float(issued))
        return Permit(sub, plan, frozenset(features), float(expires), jti)

    def _claims(self, token: str) -> dict:
        parts = token.split(".")
        if len(token) > MAX_TOKEN_CHARS or len(parts) != 3 or parts[0] != "v1":
            raise _invalid()
        try:
            signature = _decode(parts[2])
            payload = _decode(parts[1])
        except (ValueError, binascii.Error):
            raise _invalid() from None
        message = f"stemlab-permit.v1.{parts[1]}".encode("ascii")
        if not any(_verifies(key, signature, message) for key in self._keys):
            raise _invalid()
        try:
            claims = json.loads(payload)
        except ValueError:
            raise _invalid() from None
        if not isinstance(claims, dict):
            raise _invalid()
        return claims

    def spend(self, permit: Permit, feature: str) -> Callable[[], None]:
        """İzni bu iş için kullanılmış sayar. Dönen işlev, iş başlamadıysa geri verir."""
        key = (permit.id, feature)
        with self._lock:
            now = self._clock()
            self._spent = {k: t for k, t in self._spent.items() if t > now}
            if key in self._spent:
                raise PermitError("permit_used", "Bu izinle zaten bir iş başlatıldı.")
            self._spent[key] = permit.expires + CLOCK_SKEW + MAX_LIFETIME

        def give_back() -> None:
            with self._lock:
                self._spent.pop(key, None)

        return give_back


def _verifies(key: Ed25519PublicKey, signature: bytes, message: bytes) -> bool:
    try:
        key.verify(signature, message)
    except InvalidSignature:
        return False
    return True


class MediaSigner:
    """Başlık taşıyamayan adresler için (``<audio>``, bağlantı, olay akışı) kısa ömürlü imza.

    İmza yolun tamamını kapsar: başka bir işin ya da kanalın adresinde geçmez. Anahtar her
    açılışta yeniden üretilir, diske yazılmaz.
    """

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._secret = secrets.token_bytes(32)
        self._clock = clock

    def _mac(self, path: str, expires: str) -> str:
        message = f"stemlab-media.v1\n{expires}\n{path}".encode()
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def sign(self, path: str) -> str:
        expires = str(int(self._clock()) + MEDIA_LIFETIME)
        return f"{expires}.{self._mac(path, expires)}"

    def valid(self, path: str, token: str) -> bool:
        expires, _, mac = token.partition(".")
        if not re.fullmatch(r"[0-9]{1,12}", expires) or not mac.isascii():
            return False
        return hmac.compare_digest(mac, self._mac(path, expires)) and self._clock() < int(expires)
