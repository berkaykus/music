from __future__ import annotations

import os
import subprocess
import sys

import pytest
from engine_signals import needs_ffmpeg

from stemlab import cli
from stemlab.engine import get_engine

pytestmark = needs_ffmpeg


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch):
    monkeypatch.setenv("STEMLAB_BACKEND", "fake")
    get_engine.cache_clear()
    yield
    get_engine.cache_clear()


def test_separate(make_wav, tmp_path, capsys):
    out = tmp_path / "cikti"
    code = cli.main(["separate", str(make_wav()), "-o", str(out), "--split-drums",
                     "--format", "flac", "--preset", "fast"])  # fmt: skip
    assert code == 0
    assert len(list(out.iterdir())) == 12
    assert (out / "kaynak - hihat.flac").exists()
    assert "toplam hatası" in capsys.readouterr().out


def test_mixdown_and_selection(make_wav, tmp_path):
    out = tmp_path / "cikti"
    code = cli.main(["separate", str(make_wav()), "-o", str(out), "--layout", "mixdown",
                     "--stems", "drums,bass", "--gain", "bass=-3"])  # fmt: skip
    assert code == 0
    assert [p.name for p in out.iterdir()] == ["kaynak - mix.wav"]


def test_errors(tmp_path, make_wav, capsys):
    assert cli.main(["separate", str(tmp_path / "yok.mp3"), "-o", str(tmp_path / "o")]) == 1
    code = cli.main(["separate", str(make_wav()), "-o", str(tmp_path / "o"), "--stems", "kick"])
    assert code == 1
    assert "üretilmeyen" in capsys.readouterr().err


def test_presets(capsys):
    assert cli.main(["presets"]) == 0
    assert "studio" in capsys.readouterr().out


def test_serve_passes_uvicorn_options(monkeypatch, tmp_path):
    uvicorn = pytest.importorskip("uvicorn")
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    assert cli.main(["serve", "--port", "8123", "--data-dir", str(tmp_path)]) == 0
    assert seen == {"host": "127.0.0.1", "port": 8123, "timeout_graceful_shutdown": 3}


def test_legacy_console_encoding(make_wav, tmp_path):
    """Türkçe harfi taşımayan kod sayfasında (cp437 gibi) çıktı hata vermemeli."""
    env = {**os.environ, "PYTHONIOENCODING": "cp437", "STEMLAB_BACKEND": "fake"}
    command = [sys.executable, "-m", "stemlab.cli"]
    for args in (
        ["presets"],
        ["separate", str(make_wav(name="şarkı ğ.wav")), "-o", str(tmp_path / "çıktı")],
    ):
        run = subprocess.run([*command, *args], env=env, capture_output=True, check=False)
        assert run.returncode == 0, run.stderr.decode("cp437")
