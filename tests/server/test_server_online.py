"""Çevrimiçi kip: site denetimi, izinler, imzalı adresler. Yerel kip etkilenmez."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import time
import uuid

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from server_helpers import local_client, make_wav, upload, wait_for
from test_server_desktop import FakeBridge

from stemlab import cli
from stemlab.server import online, permits
from stemlab.server.app import create_app

SITE = "https://site.example"
KEY = Ed25519PrivateKey.generate()
EVERYTHING = list(online.FEATURES)


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def public(key: Ed25519PrivateKey) -> str:
    return b64(key.public_key().public_bytes_raw())


def issue(install: str, features=(), key=KEY, **changes) -> str:
    now = int(time.time())
    claims = {
        "sub": "hesap-1",
        "plan": "paid",
        "features": list(features),
        "iat": now,
        "exp": now + 600,
        "jti": uuid.uuid4().hex,
        "aud": install,
        **changes,
    }
    body = b64(json.dumps(claims).encode())
    return f"v1.{body}.{b64(key.sign(f'stemlab-permit.v1.{body}'.encode()))}"


@pytest.fixture
def online_env(monkeypatch):
    monkeypatch.setenv("STEMLAB_MODE", "online")
    monkeypatch.setenv("STEMLAB_SITE_ORIGINS", f"{SITE}, http://localhost:5173")
    monkeypatch.setenv("STEMLAB_PERMIT_PUBLIC_KEY", public(KEY))


@pytest.fixture
def site(online_env, engine, data_dir):
    """Siteden gelen istemci; her isteğe Origin ekler."""
    with local_client(create_app(engine, data_dir), headers={"Origin": SITE}) as client:
        client.install = client.get("/api/engine").json()["installation_id"]
        yield client


def allow(client, *features, **changes) -> dict[str, str]:
    return {"Authorization": f"Bearer {issue(client.install, features, **changes)}"}


def start_job(client, preset="balanced", headers=None, content=None):
    options = json.dumps({"preset": preset, "auto_split": False})
    return client.post(
        "/api/jobs",
        files={"file": ("a.wav", content or make_wav(), "audio/wav")},
        data={"options": options},
        headers=headers if headers is not None else allow(client, "separate"),
    )


def finished(client) -> str:
    created = start_job(client)
    assert created.status_code == 201, created.text
    job = created.json()["id"]
    done = lambda: client.get(f"/api/jobs/{job}", headers=allow(client)).json()["status"] == "done"
    wait_for(done)
    return job


def refused(response, status: int, code: str) -> None:
    assert (response.status_code, response.json().get("code")) == (status, code), response.text
    assert response.json()["detail"]


# -- kaynak site ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin",
    ["https://evil.example", "https://site.example.evil.example", "http://site.example", "null", ""]
    + ["http://127.0.0.1:8000", "https://site.example:8443", "https://SITE.example"],
)
def test_foreign_site_is_refused_even_with_a_valid_permit(site, origin):
    for path in ("/api/engine", "/api/jobs"):
        response = site.get(path, headers={"Origin": origin, **allow(site, *EVERYTHING)})
        refused(response, 403, "origin_not_allowed")
        assert "access-control-allow-origin" not in response.headers
    preflight = site.options("/api/jobs", headers={"Origin": origin})
    assert preflight.status_code == 403


def test_missing_origin_and_foreign_host_are_refused(site, online_env):
    bare = TestClient(site.app, base_url="http://127.0.0.1:8000")
    refused(bare.get("/api/engine"), 403, "origin_not_allowed")
    refused(bare.get("/api/jobs", headers=allow(site)), 403, "origin_not_allowed")
    for host in ("evil.example:8000", "192.168.1.5:8000", "127.0.0.1:9000"):
        refused(site.get("/api/engine", headers={"Host": host}), 403, "origin_not_allowed")


def test_preflight_and_cors_headers(site):
    headers = {
        "Access-Control-Request-Method": "PUT",
        "Access-Control-Request-Headers": "authorization,content-type",
        "Access-Control-Request-Private-Network": "true",
    }
    response = site.options("/api/jobs/aaaaaaaaaaaa/pitch", headers=headers)
    assert response.status_code == 204
    assert response.headers["access-control-allow-origin"] == SITE
    assert response.headers["access-control-allow-private-network"] == "true"
    assert "authorization" in response.headers["access-control-allow-headers"]
    assert "PUT" in response.headers["access-control-allow-methods"]
    # Hata yanıtı da okunabilmeli, yoksa site nedeni göremez.
    answer = site.get("/api/jobs")
    assert answer.headers["access-control-allow-origin"] == SITE
    assert answer.headers["vary"] == "Origin"
    for name in ("Content-Disposition", "X-Stemlab-Warnings"):
        assert name in answer.headers["access-control-expose-headers"]


def test_unexpected_error_is_still_readable_by_the_site(site, monkeypatch):
    monkeypatch.setattr(
        type(site.app.state.jobs), "list", lambda self: (_ for _ in ()).throw(RuntimeError("x"))
    )
    response = site.get("/api/jobs", headers=allow(site))
    refused(response, 500, "internal_error")
    assert response.headers["access-control-allow-origin"] == SITE


def test_engine_description(site, data_dir):
    body = site.get("/api/engine").json()
    assert body["mode"] == "online" and body["api"] == online.API_LEVEL
    assert body["capabilities"] == EVERYTHING
    assert re.fullmatch("[0-9a-f]{32}", body["installation_id"])
    assert online.installation_id(data_dir) == body["installation_id"]  # kalıcı


# -- izin -----------------------------------------------------------------------------


def test_no_permit_is_refused(site):
    for method, path in (
        ("GET", "/api/health"),
        ("GET", "/api/jobs"),
        ("DELETE", "/api/jobs/aaaaaaaaaaaa"),
        ("POST", "/api/media-url"),
    ):
        refused(site.request(method, path), 401, "permit_missing")
    refused(start_job(site, headers={}), 401, "permit_missing")
    refused(site.get("/api/jobs", headers={"Authorization": "Basic eDp5"}), 401, "permit_missing")


def test_expired_permit_is_refused(site):
    now = int(time.time())
    old = allow(site, *EVERYTHING, iat=now - 1200, exp=now - 300)
    refused(site.get("/api/jobs", headers=old), 401, "permit_expired")
    refused(start_job(site, headers=old), 401, "permit_expired")
    # Küçük saat farkı hoş görülür.
    close = allow(site, iat=now - 900, exp=now - 60)
    assert site.get("/api/jobs", headers=close).status_code == 200
    ahead = allow(site, iat=now + 600, exp=now + 1200)
    refused(site.get("/api/jobs", headers=ahead), 401, "permit_not_yet_valid")


def test_turning_the_clock_back_does_not_revive_a_permit():
    now = [1_800_000_000.0]
    checker = permits.PermitChecker((public(KEY),), "kurulum", clock=lambda: now[0])
    old = issue("kurulum", iat=int(now[0]), exp=int(now[0]) + 600)
    checker.check(old)
    now[0] += 3600
    checker.check(issue("kurulum", iat=int(now[0]), exp=int(now[0]) + 600))
    now[0] -= 3600
    with pytest.raises(permits.PermitError) as error:
        checker.check(old)
    assert error.value.code == "permit_expired"


def test_permit_of_another_installation_is_refused(site):
    other = {"Authorization": f"Bearer {issue('0' * 32, EVERYTHING)}"}
    refused(site.get("/api/jobs", headers=other), 401, "permit_wrong_engine")


def test_tampered_or_badly_signed_permit_is_refused(site):
    good = issue(site.install, [])
    _, body, signature = good.split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=="))
    claims["features"] = EVERYTHING
    now = int(time.time())
    bad = [
        f"v1.{b64(json.dumps(claims).encode())}.{signature}",
        f"v1.{body}.{b64(bytes(64))}",
        f"v1.{body}.",
        f"v2.{body}.{signature}",
        f"{body}.{signature}",
        "çöp",
        issue(site.install, EVERYTHING, key=Ed25519PrivateKey.generate()),
        issue(site.install, EVERYTHING, iat=now, exp=now + 3600),  # 15 dakikadan uzun
        issue(site.install, EVERYTHING, exp=None),
        issue(site.install, EVERYTHING, sub=""),
    ]
    for token in bad:
        header = {"Authorization": f"Bearer {token}".encode()}
        refused(site.get("/api/jobs", headers=header), 401, "permit_invalid")


def test_several_keys_are_accepted_for_rotation(online_env, engine, data_dir, monkeypatch):
    following = Ed25519PrivateKey.generate()
    monkeypatch.setenv("STEMLAB_PERMIT_PUBLIC_KEY", f"{public(KEY)},{public(following)}")
    with local_client(create_app(engine, data_dir), headers={"Origin": SITE}) as client:
        install = client.get("/api/engine").json()["installation_id"]
        for key in (KEY, following):
            header = {"Authorization": f"Bearer {issue(install, key=key)}"}
            assert client.get("/api/jobs", headers=header).status_code == 200


# -- plan -----------------------------------------------------------------------------


def test_feature_outside_the_plan_is_refused(site):
    refused(start_job(site, headers=allow(site, "notes")), 403, "feature_not_in_plan")
    studio = start_job(site, "studio", headers=allow(site, "separate"))
    refused(studio, 403, "feature_not_in_plan")
    assert studio.json()["feature"] == "studio"
    assert site.get("/api/jobs", headers=allow(site)).json() == []
    assert start_job(site, "studio", allow(site, "separate", "studio")).status_code == 201


def test_notes_and_pitch_need_their_own_feature_but_reading_does_not(site):
    job = f"/api/jobs/{finished(site)}"
    settings = {"semitones": {"vocals": 1.0}, "preserve_voice": True}
    wrong = allow(site, "separate", "studio")
    refused(site.post(f"{job}/notes", headers=wrong), 403, "feature_not_in_plan")
    refused(site.put(f"{job}/pitch", json=settings, headers=wrong), 403, "feature_not_in_plan")
    for path in ("notes", "pitch", "stems/vocals/audio", "stems/vocals/peaks", "source/audio"):
        assert site.get(f"{job}/{path}", headers=allow(site)).status_code == 200, path
    exported = site.post(f"{job}/export", json={"stems": ["vocals"]}, headers=allow(site))
    assert exported.status_code == 200 and exported.headers["content-disposition"]
    assert site.post(f"{job}/notes", headers=allow(site, "notes")).status_code == 200


def test_one_permit_starts_one_job(site):
    permit = allow(site, "separate")
    broken = start_job(site, headers=permit, content=b"ses degil")
    assert broken.status_code == 400  # iş başlamadı: izin harcanmaz
    assert start_job(site, headers=permit).status_code == 201
    refused(start_job(site, headers=permit), 401, "permit_used")
    assert site.get("/api/jobs", headers=permit).status_code == 200


# -- imzalı adres -----------------------------------------------------------------------


def signed(client, path: str) -> str:
    response = client.post("/api/media-url", json={"path": path}, headers=allow(client))
    assert response.status_code == 200, response.text
    return response.json()["url"]


def test_signed_url_works_without_headers_and_only_for_its_own_job(site):
    first, second = finished(site), finished(site)
    bare = TestClient(site.app, base_url="http://127.0.0.1:8000")
    url = signed(site, f"/api/jobs/{first}/stems/vocals/audio?v=0")
    part = bare.get(url, headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert bare.get(url, headers={"Origin": SITE}).status_code == 200
    refused(bare.get(url, headers={"Origin": "https://evil.example"}), 403, "origin_not_allowed")
    for other in (
        url.replace(first, second),
        url.replace("vocals", "drums"),
        url.replace("/audio", "/download"),
        url.replace("t=", "t=1"),
        url + "&t=x",
        url.partition("?")[0],
    ):
        refused(bare.get(other), 403, "origin_not_allowed")
    refused(bare.post(url), 403, "origin_not_allowed")
    events = bare.get(signed(site, f"/api/jobs/{first}/events"))
    assert events.headers["content-type"].startswith("text/event-stream")


def test_signed_url_expires():
    now = [1000.0]
    signer = permits.MediaSigner(clock=lambda: now[0])
    token = signer.sign("/api/jobs/a/events")
    now[0] += permits.MEDIA_LIFETIME - 1
    assert signer.valid("/api/jobs/a/events", token)
    now[0] += 2
    assert not signer.valid("/api/jobs/a/events", token)
    later = f"{int(now[0]) + 999}.{token.partition('.')[2]}"
    assert not signer.valid("/api/jobs/a/events", later)


@pytest.mark.parametrize(
    "path", ["/api/jobs", "/api/jobs/a", "/api/system", "/api/jobs/a/notes", "//evil.example/x"]
)
def test_only_media_paths_are_signed(site, path):
    response = site.post("/api/media-url", json={"path": path}, headers=allow(site))
    assert response.status_code == 422


# -- kapalı yollar ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/system/gpu-pack/install"),
        ("POST", "/api/system/gpu-pack/remove"),
        ("POST", "/api/system/pick-folder"),
        ("POST", "/api/system/open-folder"),
        ("POST", "/api/jobs/aaaaaaaaaaaa/export-to-folder"),
        ("POST", "/api/jobs/aaaaaaaaaaaa/notes/to-folder"),
        ("GET", "/api/docs"),
        ("GET", "/"),
    ],
)
def test_computer_controls_are_closed(site, method, path):
    response = site.request(method, path, headers=allow(site, *EVERYTHING))
    refused(response, 404, "not_available_online")


def test_every_route_is_either_listed_or_deliberately_closed(engine, data_dir):
    """Yeni bir uç nokta eklenince çevrimiçi kipteki durumu bilerek seçilsin."""
    closed = re.compile(r".*(to-folder|-folder|/gpu-pack/.*)|/api/(docs.*|openapi\.json)")
    paths = create_app(engine, data_dir, desktop=FakeBridge()).openapi()["paths"]
    assert len(paths) > 20
    for path, methods in paths.items():
        sample = re.sub(r"\{[^}]+\}", "x", path)
        for method in methods:
            is_open = any(
                m == method.upper() and re.fullmatch(p, sample) for m, p, _ in online.ROUTES
            )
            assert is_open != bool(closed.fullmatch(sample)), f"{method} {path}"


def test_folder_paths_are_not_told_to_the_site(site):
    paths = site.get("/api/system", headers=allow(site)).json()["paths"]
    assert set(paths.values()) == {""}


# -- açılış ayarları ve yerel kip -------------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "bilgisayar.local", ""])
def test_engine_never_listens_on_the_network(online_env, engine, data_dir, monkeypatch, host):
    with pytest.raises(online.OnlineConfigError, match=r"127\.0\.0\.1"):
        create_app(engine, data_dir, bind_host=host)
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: started.append(k))
    assert cli.main(["serve", "--host", host, "--data-dir", str(data_dir)]) == 2
    assert started == []


def test_connection_arriving_on_a_network_address_is_refused(site):
    """uvicorn başka bir adreste elle başlatılsa bile ağdan gelen bağlantı kabul edilmez."""
    scope_host = {"Host": "192.168.1.5:8000"}
    outside = TestClient(site.app, base_url="http://192.168.1.5:8000", headers={"Origin": SITE})
    refused(outside.get("/api/engine", headers=scope_host), 403, "origin_not_allowed")
    refused(
        outside.get("/api/engine", headers={"Host": "127.0.0.1:8000"}), 403, "origin_not_allowed"
    )


def test_serve_uses_the_online_port(online_env, data_dir, monkeypatch):
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: started.append(k))
    assert cli.main(["serve", "--data-dir", str(data_dir)]) == 0
    assert (started[0]["host"], started[0]["port"]) == ("127.0.0.1", online.ONLINE_PORT)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("STEMLAB_SITE_ORIGINS", ""),
        ("STEMLAB_SITE_ORIGINS", "*"),
        ("STEMLAB_SITE_ORIGINS", "https://site.example/"),
        ("STEMLAB_SITE_ORIGINS", "http://site.example"),
        ("STEMLAB_PERMIT_PUBLIC_KEY", ""),
        ("STEMLAB_PERMIT_PUBLIC_KEY", "bozuk"),
        ("STEMLAB_MODE", "onlin"),
    ],
)
def test_bad_settings_stop_the_engine(online_env, engine, data_dir, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(online.OnlineConfigError):
        create_app(engine, data_dir)


def test_development_cors_does_not_open_online_mode(online_env, engine, data_dir, monkeypatch):
    monkeypatch.setenv("STEMLAB_DEV_CORS", "1")
    with local_client(create_app(engine, data_dir)) as client:
        response = client.get("/api/engine", headers={"Origin": "http://localhost:9999"})
        refused(response, 403, "origin_not_allowed")


def test_local_mode_has_none_of_this(client, data_dir):
    assert client.get("/api/engine").status_code == 404
    assert client.post("/api/media-url", json={"path": "/x"}).status_code == 404
    assert upload(client).status_code == 201  # izin istenmez
    assert client.get("/api/system").json()["paths"]["data"]
    assert client.get("/api/health", headers={"Origin": SITE}).status_code == 403
    assert not (data_dir / "kurulum-kimligi.txt").exists()


def test_local_mode_does_not_load_the_crypto_library(data_dir):
    code = (
        "import sys; from stemlab.server.app import create_app; create_app(); "
        "assert 'cryptography' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
