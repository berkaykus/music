from __future__ import annotations

import errno
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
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
    assert len(list(out.iterdir())) == 11
    assert (out / "kaynak - hihat.flac").exists()
    assert "toplam hatası" in capsys.readouterr().out


def test_auto(make_wav, tmp_path, capsys):
    out = tmp_path / "cikti"
    assert cli.main(["separate", str(make_wav()), "-o", str(out), "--auto"]) == 0
    names = {p.stem.removeprefix("kaynak - ") for p in out.iterdir()}
    assert {*MAIN_STEMS, "lead_vocals", "wind", "other_rest"} <= names
    assert "kick" not in names  # davul yalnızca --split-drums ile bölünür
    out = tmp_path / "davullu"
    assert cli.main(["separate", str(make_wav()), "-o", str(out), "--auto", "--split-drums"]) == 0
    assert "kick" in {p.stem.removeprefix("kaynak - ") for p in out.iterdir()}


def test_pitch(make_wav, tmp_path, capsys):
    """--pitch davul dışındaki kanalları kaydırır; boy değişmez, davul bit bit aynı kalır."""
    import soundfile as sf

    source = make_wav()
    plain, moved, all_moved = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    assert cli.main(["separate", str(source), "-o", str(plain)]) == 0
    assert cli.main(["separate", str(source), "-o", str(moved), "--pitch", "2"]) == 0
    command = ["separate", str(source), "-o", str(all_moved), "--pitch", "-3.5", "--pitch-drums"]
    assert cli.main(command) == 0
    assert "Ton değiştiriliyor: vocals" in capsys.readouterr().err

    def read(folder: Path, name: str) -> np.ndarray:
        return sf.read(str(folder / f"kaynak - {name}.wav"), dtype="float32")[0]

    for name in MAIN_STEMS:
        before, after = read(plain, name), read(moved, name)
        assert after.shape == before.shape
        changed = not np.array_equal(before, after)
        assert changed == (name != "drums" and bool(before.any())), name
    assert not np.array_equal(read(plain, "drums"), read(all_moved, "drums"))
    with pytest.raises(SystemExit):
        cli.main(["separate", str(source), "-o", str(tmp_path / "d"), "--pitch", "13"])


def test_absent_instrument(make_wav, tmp_path, capsys):
    """Seçilen alt kanal şarkıda yoksa geri kalanlar yazılır; hiçbiri yoksa hata verilir."""
    silent = make_wav(data=np.zeros((44100, 2), dtype=np.float32))
    command = ["separate", str(silent), "--split-other"]
    out = tmp_path / "a"
    assert cli.main([*command, "-o", str(out), "--stems", "bass,organ"]) == 0
    assert [p.name for p in out.iterdir()] == ["kaynak - bass.wav"]
    assert "bu şarkıda bulunamadı: organ" in capsys.readouterr().err
    out = tmp_path / "b"
    assert cli.main([*command, "-o", str(out), "--stems", "organ"]) == 1
    assert "hiçbiri bu şarkıda bulunamadı" in capsys.readouterr().err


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


def test_transcribe(tmp_path, capsys):
    """Ayrılmış kanal klasöründen nota, tab ve bilgi dosyası yazılır; özet ekrana da basılır."""
    import soundfile as sf

    pytest.importorskip("librosa")
    folder, out = tmp_path / "kanallar", tmp_path / "nota"
    folder.mkdir()
    rate = 22050
    time = np.arange(int(0.45 * rate)) / rate
    tones = []
    for pitch in [45, 41, 43, 45, 38, 40, 45, 45] * 4:  # La minör, 120 vuruş/dk
        wave = sum(np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * h * time) / h
                   for h in range(1, 6))  # fmt: skip
        tones.append(np.pad(0.2 * wave * np.exp(-4 * time), (0, rate // 2 - len(time))))
    sf.write(folder / "şarkı - bass.wav", np.concatenate(tones), rate)
    command = ["transcribe", str(folder), "-o", str(out), "--raw-timing"]
    assert cli.main(command) == 0
    names = {p.name.removeprefix("şarkı - ") for p in out.iterdir()}
    assert names == {
        "bas.mid", "bas.musicxml", "bas tab.txt", "notalar.mid", "akorlar.txt", "bilgi.txt",
    }  # fmt: skip
    printed = capsys.readouterr().out
    assert "La minör" in printed
    assert "32 nota" in printed
    assert "hazır akor modeli birlikte" in printed
    options = ["--chords", "simple", "--chord-names", "en", "--no-chord-model"]
    assert cli.main([*command[:3], str(tmp_path / "sade"), *options]) == 0
    chart = (tmp_path / "sade" / "şarkı - akorlar.txt").read_text("utf-8")
    chords = chart.partition("Akorlar: ")[2].split("\n")[0]
    chords = re.sub(r" \d+ sn", "", chords)  # süreler akor adı sanılmasın
    assert chords and not re.search(r"sus|dim|aug|add|[679]|La|Re|Mi", chords), chart
    assert "akor modeli kapalı" in (tmp_path / "sade" / "şarkı - bilgi.txt").read_text("utf-8")
    by_hand = ["--tempo", "half", "--beats-per-bar", "3", "--bar-shift", "-1", "--key", "Mim"]
    assert cli.main([*command[:3], str(tmp_path / "elle"), *by_hand, "--no-chord-model"]) == 0
    info = (tmp_path / "elle" / "şarkı - bilgi.txt").read_text("utf-8")
    assert "Mi minör" in info and "(elle verildi; bulunan: La " in info
    assert "3/4 (elle verildi" in info and "(-1 vuruş elle kaydırıldı)" in info
    for wrong in (["--tempo", "hızlı"], ["--tempo", "5"], ["--key", "X"], ["--beats-per-bar", "5"]):
        try:
            assert cli.main([*command, *wrong]) == 1
        except SystemExit as exc:
            assert exc.code == 2
    assert cli.main(["transcribe", str(tmp_path / "yok"), "-o", str(out)]) == 1
    assert "Klasör bulunamadı" in capsys.readouterr().err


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
