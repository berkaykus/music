"""Yükleme: akış, boyut sınırı, doğrulama, dosya adı güvenliği."""

from __future__ import annotations

import json
from urllib.parse import unquote

import httpx
import pytest
from fastapi.testclient import TestClient
from server_helpers import done_job, make_wav, upload

from stemlab.server.app import create_app
from stemlab.server.storage import safe_base_name, safe_filename


def assert_nothing_left(data_dir):
    assert not any((data_dir / "jobs").iterdir())
    assert not any((data_dir / "tmp").iterdir())


@pytest.mark.parametrize("content", [b"bu bir ses dosyasi degil" * 100, b""])
def test_not_audio(client, data_dir, content):
    response = client.post("/api/jobs", files={"file": ("a.mp3", content)})
    assert response.status_code == 400
    assert "dosya" in response.json()["detail"].lower()
    assert_nothing_left(data_dir)


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setenv("STEMLAB_MAX_UPLOAD_MB", "0.1")


def test_too_large(small_limit, engine, data_dir):
    with TestClient(create_app(engine, data_dir)) as client:
        # bildirilen boyut payın altında: sınır akış sırasında yakalanır
        response = upload(client, content=make_wav(1.0))
        assert response.status_code == 413
        assert "0.1 MB" in response.json()["detail"]
        assert_nothing_left(data_dir)
        assert upload(client, content=make_wav(0.2)).status_code == 201


@pytest.mark.parametrize("chunked", [False, True])
def test_too_large_over_real_http(small_limit, live_url, data_dir, chunked):
    """İstemci gövdenin tamamını gönderirken 413 yanıtını okuyabilmeli."""
    boundary = "sinir"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
    ).encode()
    body = head + b"\0" * (20 * 1024 * 1024) + f"\r\n--{boundary}--\r\n".encode()
    content = (body[i : i + 65536] for i in range(0, len(body), 65536)) if chunked else body
    response = httpx.post(
        f"{live_url}/api/jobs",
        content=content,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=60,
    )
    assert response.status_code == 413
    assert_nothing_left(data_dir)


def test_truncated_body(client, data_dir):
    body = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nabc'
    response = client.post(
        "/api/jobs", content=body, headers={"Content-Type": "multipart/form-data; boundary=x"}
    )
    assert response.status_code == 400
    assert_nothing_left(data_dir)


@pytest.mark.parametrize(
    "options",
    ["{", "[]", '{"preset":"yok"}', '{"preset":"fast","split_drums":true}', '{"preset":5}'],
)
def test_bad_options(client, data_dir, options):
    response = client.post(
        "/api/jobs", files={"file": ("a.wav", make_wav())}, data={"options": options}
    )
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)
    assert_nothing_left(data_dir)


def test_missing_file_and_wrong_content_type(client):
    assert client.post("/api/jobs", files={"options": (None, "{}")}).status_code == 422
    assert client.post("/api/jobs", json={}).status_code == 422


def test_options_optional_and_sent_as_blob(client):
    files = {"file": ("a.wav", make_wav())}
    assert client.post("/api/jobs", files=files).json()["options"]["preset"] == "balanced"
    files["options"] = ("blob", json.dumps({"preset": "fast"}), "application/json")
    assert client.post("/api/jobs", files=files).json()["options"]["preset"] == "fast"


def test_hostile_filename_never_reaches_paths(client, engine, data_dir, tmp_path):
    job = done_job(client, filename="../../../kötü: ad?.wav/../x y.WAV")
    assert job["filename"] == "x y.WAV"
    assert (data_dir / "jobs" / job["id"] / "source.wav").is_file()
    job = done_job(client, filename="..\\..\\a:b*c.w$v")
    assert job["filename"] == "a_b_c.w$v"
    assert (data_dir / "jobs" / job["id"] / "source.bin").is_file()
    client.post(f"/api/jobs/{job['id']}/export", json={"stems": ["bass"]})
    assert engine.last_export[1].base_name == "a_b_c.w$v"
    assert {p.name for p in tmp_path.iterdir()} == {"data"}


TRICKY_NAMES = {
    "Güneşli Gün (şarkı).mp3": "Güneşli Gün (şarkı)",
    "İĞÜŞÖÇ ığüşöç.wav": "İĞÜŞÖÇ ığüşöç",
    "s\u0327arkı.mp3": "şarkı",  # macOS ayrışık yazımı
    "...": "track",
    "": "track",
    "a/b": "b",
    "C:\\Müzik\\Gün.mp3": "Gün",
    'a<b>c:d"e|f?g*h.wav': "a_b_c_d_e_f_g_h",
    "sekme\tve\x00satır\r\n.wav": "sekme vesatır",
    "nokta ve boşluk. . .wav": "nokta ve boşluk",
    "CON.wav": "_CON",
    "nul": "_nul",
    "Com1.tar.gz": "_Com1.tar",
    "LPT9 .wav": "_LPT9",
    "CONCERTO.wav": "CONCERTO",
    "ş" * 300 + ".wav": "ş" * 80,
}


@pytest.mark.parametrize(("name", "expected"), TRICKY_NAMES.items(), ids=range(len(TRICKY_NAMES)))
def test_names_are_valid_files_everywhere(tmp_path, name, expected):
    """Dosyayı gerçekten oluşturur; Windows'ta geçersiz ad burada hata verir."""
    base, shown = safe_base_name(name), safe_filename(name)
    assert base == expected
    for candidate in {f"{base}.wav", shown}:
        (tmp_path / candidate).write_bytes(b"x")
        assert candidate in {p.name for p in tmp_path.iterdir()}
        assert (tmp_path / candidate).stat().st_size == 1


def test_turkish_name_in_downloads(client):
    job = done_job(client, filename="Güneşli Gün (şarkı).mp3")
    assert (job["filename"], job["title"]) == ("Güneşli Gün (şarkı).mp3", "Güneşli Gün (şarkı)")
    url = f"/api/jobs/{job['id']}/export"
    for body, expected in (
        ({"stems": ["bass"]}, "Güneşli Gün (şarkı) - bass.wav"),
        ({}, "Güneşli Gün (şarkı) - kanallar.zip"),
    ):
        header = client.post(url, json=body).headers["content-disposition"]
        prefix = "attachment; filename*=utf-8''"
        assert header.isascii() and header.startswith(prefix)
        assert unquote(header.removeprefix(prefix)) == expected
