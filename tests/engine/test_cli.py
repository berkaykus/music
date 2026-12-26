from __future__ import annotations

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest
from engine_signals import needs_ffmpeg

from stemlab import cli, gpu_pack
from stemlab.engine import StemEngine, get_engine
from stemlab.types import MAIN_STEMS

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


@pytest.mark.parametrize(
    "options, text",
    [
        (["--layout", "multichannel", "--format", "flac"], "8 kanal"),
        (["--layout", "multichannel", "--format", "mp3"], "yalnızca WAV ya da FLAC"),
        (["--sample-rate", "1000"], "örnek hızı"),
        (["--format", "mp3", "--bitrate", "600"], "bit hızı"),
        (["--format", "ogg", "--bitrate", "40"], "en az 48"),
        (["--stems", ","], "seçilmedi"),
    ],
)
def test_bad_export_options_fail_before_separation(
    make_wav, tmp_path, capsys, monkeypatch, options, text
):
    monkeypatch.setattr(StemEngine, "separate", lambda *a, **k: pytest.fail("ayırma başladı"))
    out = tmp_path / "cikti"
    assert cli.main(["separate", str(make_wav()), "-o", str(out), *options]) == 1
    assert text in capsys.readouterr().err
    assert not out.exists()


def test_failed_export_keeps_stems(make_wav, tmp_path, capsys, monkeypatch):
    def fail(self, stems, out_dir, options):
        (Path(out_dir) / "sarki - vocals.mp3").write_bytes(b"yarim")
        raise RuntimeError("ffmpeg mp3 yazamadı")

    monkeypatch.setattr(StemEngine, "export_with_warnings", fail)
    out = tmp_path / "cikti"
    source = make_wav(name="sarki.wav")
    assert cli.main(["separate", str(source), "-o", str(out), "--format", "mp3"]) == 1
    names = {p.name for p in out.iterdir()}
    assert names == {f"sarki - {name}.wav" for name in MAIN_STEMS}
    assert "32 bit WAV olarak çıktı klasöründe bırakıldı" in capsys.readouterr().err


def test_existing_files_are_not_overwritten(make_wav, tmp_path):
    source, out = make_wav(name="a.wav"), tmp_path / "cikti"
    command = ["separate", str(source), "-o", str(out), "--stems", "vocals, vocals,bass"]
    assert cli.main(command) == 0
    first = (out / "a - vocals.wav").stat().st_mtime_ns
    assert cli.main(command) == 0
    assert {p.name for p in out.iterdir()} == {
        "a - vocals.wav", "a - bass.wav", "a (2) - vocals.wav", "a (2) - bass.wav"
    }  # fmt: skip
    assert (out / "a - vocals.wav").stat().st_mtime_ns == first


@pytest.mark.parametrize(
    "error, text",
    [
        (OSError(errno.ENOSPC, "No space left on device"), "Diskte yer kalmadı"),
        (PermissionError(errno.EACCES, "Permission denied", "x.wav"), "Erişim izni yok"),
        (ConnectionError("no route"), "ağ hatası"),
    ],
)
def test_os_errors_are_one_line(make_wav, tmp_path, capsys, monkeypatch, error, text):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(StemEngine, "separate", fail)
    assert cli.main(["separate", str(make_wav()), "-o", str(tmp_path / "o")]) == 1
    assert capsys.readouterr().err.strip().splitlines() == [
        line for line in [f"Hata: {cli._describe(error)}"] if text in line
    ]


def test_output_path_is_a_file(make_wav, tmp_path, capsys):
    target = tmp_path / "dosya"
    target.write_text("x", encoding="utf-8")
    assert cli.main(["separate", str(make_wav()), "-o", str(target)]) == 1
    assert "Çıktı yolu bir klasör değil" in capsys.readouterr().err


@pytest.mark.parametrize("broken", [False, True])
def test_gpu_pack_is_checked_first(monkeypatch, broken, capsys):
    calls = []

    def ensure():
        calls.append("gpu")
        if broken:
            raise RuntimeError("bozuk paket")
        return False

    monkeypatch.setattr(gpu_pack, "ensure_usable", ensure)
    monkeypatch.setattr(cli, "_serve", lambda args: calls.append("serve") or 0)
    monkeypatch.setattr(cli, "_separate", lambda args: calls.append("separate") or 0)
    assert cli.main(["serve"]) == 0
    assert cli.main(["separate", "a", "-o", "b"]) == 0
    assert calls == ["gpu", "serve", "gpu", "separate"]
