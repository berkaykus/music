from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from engine_signals import ffmpeg_decode, music, needs_ffmpeg

from stemlab import audio, paths
from stemlab.export import safe_name
from stemlab.types import ExportOptions, StemFile


@pytest.fixture
def stems(tmp_path):
    def make(names=("vocals", "drums"), rate=44100, channels=2, seconds=1.0, level=0.3):
        made = []
        for index, name in enumerate(names):
            path = tmp_path / f"{name}.wav"
            data = music(seconds, rate, channels, level) * (1 - 0.1 * index)
            sf.write(path, data, rate, subtype="FLOAT")
            made.append(StemFile(name, path, None, float(np.abs(data).max()), -20.0, False))
        return made

    return make


@pytest.mark.parametrize("fmt", ["wav", "flac", "aiff"])
@pytest.mark.parametrize(("depth", "limit"), [("16", 2.0 / 32768), ("24", 0.6 / (1 << 23)),
                                              ("32f", 0.0)])  # fmt: skip
def test_lossless(engine, stems, tmp_path, fmt, depth, limit):
    items = stems()
    options = ExportOptions(format=fmt, bit_depth=depth, base_name="Şarkı")
    paths = engine.export(items, tmp_path / "out", options)
    assert [p.name for p in paths] == [f"Şarkı - vocals.{fmt}", f"Şarkı - drums.{fmt}"]
    if fmt == "flac" and depth == "32f":
        depth, limit = "24", 0.6 / (1 << 23)
    expected = {"16": "PCM_16", "24": "PCM_24", "32f": "FLOAT"}[depth]
    for item, path in zip(items, paths, strict=True):
        assert sf.info(path).subtype == expected
        original, written = sf.read(item.path)[0], sf.read(path)[0]
        assert written.shape == original.shape
        assert np.abs(written - original).max() <= limit
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(p.name for p in paths)


def test_dither_decorrelates_error(engine, stems, tmp_path):
    t = np.arange(44100) / 44100
    quiet = np.repeat((0.6 / 32768 * np.sin(2 * np.pi * 441 * t))[:, None], 2, 1)
    item = stems(("vocals",))[0]
    sf.write(item.path, quiet.astype(np.float32), 44100, subtype="FLOAT")

    def third_harmonic(dither):
        options = ExportOptions(bit_depth="16", dither=dither, base_name=str(dither))
        path = engine.export([item], tmp_path, options)[0]
        spectrum = np.abs(np.fft.rfft(sf.read(path)[0][:, 0]))
        return spectrum[1323] / spectrum[441]

    assert third_harmonic(False) > 0.05
    assert third_harmonic(True) < 0.02


@pytest.mark.parametrize(("source", "target"), [(44100, 48000), (96000, 44100), (48000, 96000)])
def test_sample_rate_conversion(engine, stems, tmp_path, source, target):
    item = stems(("vocals",), rate=source)[0]
    options = ExportOptions(bit_depth="32f", sample_rate=target)
    info = sf.info(engine.export([item], tmp_path / "out", options)[0])
    assert info.samplerate == target
    assert info.frames == round(source * target / source)


@needs_ffmpeg
@pytest.mark.parametrize(("fmt", "codec"), [("mp3", "mp3"), ("m4a", "aac"), ("ogg", "vorbis")])
@pytest.mark.parametrize(("rate", "channels"), [(44100, 2), (96000, 2), (22050, 1), (88200, 1)])
def test_lossy(engine, stems, tmp_path, fmt, codec, rate, channels):
    item = stems(("vocals",), rate=rate, channels=channels, seconds=2.0)[0]
    path = engine.export([item], tmp_path / "out", ExportOptions(format=fmt))[0]
    info = engine.probe(path)
    assert info.codec == codec and info.channels == channels
    if fmt in ("mp3", "ogg"):
        assert info.sample_rate == {96000: 48000, 88200: 44100}.get(rate, rate)
    else:
        assert info.sample_rate == rate
    assert info.duration == pytest.approx(2.0, abs=0.08)


@needs_ffmpeg
def test_mp3_bitrate_and_alignment(engine, stems, tmp_path):
    item = stems(("vocals",), seconds=4.0)[0]
    path = engine.export([item], tmp_path / "out", ExportOptions(format="mp3"))[0]
    probe = subprocess.run(
        [paths.ffprobe_exe(), "-v", "error", "-show_entries", "stream=bit_rate",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert int(probe.stdout) == 320000
    decoded, original = ffmpeg_decode(path, 44100, 2), sf.read(item.path)[0]
    assert len(decoded) == len(original)
    assert np.corrcoef(decoded[:, 0], original[:, 0])[0, 1] > 0.99


@pytest.mark.parametrize("channels", [1, 2])
def test_multichannel(engine, stems, tmp_path, channels):
    items = stems(("vocals", "drums", "bass", "guitar"), channels=channels)
    for fmt in ("wav", "flac"):
        options = ExportOptions(format=fmt, layout="multichannel")
        (path,) = engine.export(items, tmp_path / "out", options)
        written = sf.read(path)[0]
        assert written.shape[1] == 8
        for index, item in enumerate(items):
            original = sf.read(item.path, always_2d=True)[0]
            assert np.abs(written[:, 2 * index : 2 * index + 2] - original).max() < 1e-6


def test_multichannel_limits(engine, stems, tmp_path):
    items = stems(("vocals", "drums", "bass", "guitar", "piano"))
    with pytest.raises(ValueError, match="FLAC en çok 8 kanal"):
        engine.export(items, tmp_path, ExportOptions(format="flac", layout="multichannel"))
    with pytest.raises(ValueError, match="WAV ya da FLAC"):
        engine.export(items, tmp_path, ExportOptions(format="mp3", layout="multichannel"))
    assert audio.container_for("wav", 12, 44100 * 3600, 3) == "RF64"
    assert audio.container_for("wav", 2, 44100 * 60, 3) == "WAV"


def test_mixdown_gains(engine, stems, tmp_path):
    items = stems()
    options = ExportOptions(bit_depth="32f", layout="mixdown", gains_db={"vocals": -6.0})
    (path,) = engine.export(items, tmp_path / "out", options)
    vocals, drums = (sf.read(i.path)[0] for i in items)
    assert np.abs(sf.read(path)[0] - (vocals * 10 ** (-6 / 20) + drums)).max() < 1e-6


@pytest.mark.parametrize("channels", [1, 2])
def test_mixdown_does_not_clip_integers(engine, stems, tmp_path, channels):
    items = stems(level=0.9, channels=channels)
    options = ExportOptions(bit_depth="24", layout="mixdown")
    (path,), warnings = engine.export_with_warnings(items, tmp_path / "out", options)
    mixed = sf.read(path)[0]
    assert mixed.shape[1] == 2
    assert np.abs(mixed).max() == pytest.approx(10 ** (-0.3 / 20), abs=1e-4)
    assert "kısıldı" in warnings[0]
    # Kayan nokta biçiminde düzeye dokunulmaz.
    options = ExportOptions(bit_depth="32f", layout="mixdown", base_name="f")
    (path,), warnings = engine.export_with_warnings(items, tmp_path / "out", options)
    assert np.abs(sf.read(path)[0]).max() > 1.5 and not warnings


def test_separate_reports_clipping(engine, stems, tmp_path):
    items = stems(("vocals",), level=1.4)
    (path,), warnings = engine.export_with_warnings(items, tmp_path / "o", ExportOptions())
    assert "vocals" in warnings[0]
    assert sf.read(path)[0].max() < 1.0 + 1e-6 and sf.read(path)[0].min() >= -1.0


@pytest.mark.parametrize("bad", [
    {"format": "wma"}, {"bit_depth": "8"}, {"layout": "zip"}, {"sample_rate": 1},
])  # fmt: skip
def test_invalid_options(engine, stems, tmp_path, bad):
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        engine.export(stems(), tmp_path, ExportOptions(**bad))
    with pytest.raises(ValueError):
        engine.export([], tmp_path, ExportOptions())


def test_base_name_cannot_escape_directory(engine, stems, tmp_path):
    options = ExportOptions(base_name='../a/b:c?"')
    (path,) = engine.export(stems(("vocals",)), tmp_path / "out", options)
    assert path.parent == tmp_path / "out" and path.exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Şarkı (1)", "Şarkı (1)"),
        ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
        ("son nokta. . ", "son nokta"),
        ("CON", "_CON"),
        ("nul.txt", "_nul.txt"),
        ("lpt1", "_lpt1"),
        ("Conga", "Conga"),
        ("...", "track"),
        ("", "track"),
        ("satır\nsonu\x00", "satır_sonu_"),
    ],
)
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected
    assert len(safe_name("ş" * 400).encode()) <= 180


def test_failed_lossy_export_leaves_nothing(engine, stems, tmp_path, monkeypatch):
    """ffmpeg erken çökerse hata iletisi gelmeli, yarım dosya kalmamalı."""
    monkeypatch.setattr(paths, "ffmpeg_exe", lambda: sys.executable)
    with pytest.raises(RuntimeError, match="mp3 yazamadı"):
        engine.export(stems(seconds=20.0), tmp_path / "out", ExportOptions(format="mp3"))
    assert list((tmp_path / "out").iterdir()) == []
