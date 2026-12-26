from __future__ import annotations

import gc
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from engine_signals import ffmpeg_decode, needs_ffmpeg

from stemlab import paths, pipeline, scratch
from stemlab.audio import AudioDecodeError
from stemlab.engine import get_engine
from stemlab.types import (
    MAIN_STEMS,
    VOCAL_SUBSTEMS,
    ExportOptions,
    JobCancelled,
    SeparationOptions,
)

pytestmark = needs_ffmpeg

DRUMS = ("kick", "snare", "toms", "hihat", "cymbals")
FULL = SeparationOptions(preset="balanced", split_drums=True, split_vocals=True)


def total(out: Path, names) -> np.ndarray:
    return sum(sf.read(out / f"{n}.wav", dtype="float64", always_2d=True)[0] for n in names)


def error_db(a: np.ndarray, b: np.ndarray) -> float:
    return 20 * np.log10(max(np.abs(a - b).max(), 1e-15))


@pytest.mark.parametrize(
    ("seconds", "rate", "channels"),
    [
        (3.0, 44100, 2),
        (3.0, 44100, 1),
        (2.0, 48000, 2),
        (2.0, 48000, 1),
        (2.0, 22050, 1),
        (2.0, 96000, 2),
        (0.5, 44100, 2),
        (0.5, 96000, 1),
        (0.01, 48000, 2),
        (3.21, 44100, 2),
    ],
)
def test_format_length_and_sum(engine, make_wav, tmp_path, seconds, rate, channels):
    path = make_wav(seconds, rate, channels)
    source = sf.read(path, dtype="float64", always_2d=True)[0]
    out = tmp_path / "out"
    result = engine.separate(path, out, FULL)

    names = [stem.name for stem in result.stems]
    assert names == [*MAIN_STEMS, *DRUMS, *VOCAL_SUBSTEMS]
    for stem in result.stems:
        assert stem.path == out / f"{stem.name}.wav"
        info = sf.info(stem.path)
        assert (info.samplerate, info.channels, info.frames) == (rate, channels, len(source))
        assert info.subtype == "FLOAT"
    assert error_db(total(out, MAIN_STEMS), source) < -120
    drums = sf.read(out / "drums.wav", dtype="float64", always_2d=True)[0]
    vocals = sf.read(out / "vocals.wav", dtype="float64", always_2d=True)[0]
    assert error_db(total(out, DRUMS), drums) < -120
    assert error_db(total(out, VOCAL_SUBSTEMS), vocals) < -120
    assert result.reconstruction_error_db < -120
    assert result.source.duration == pytest.approx(len(source) / rate)
    parents = {stem.name: stem.parent for stem in result.stems}
    assert parents["kick"] == "drums" and parents["lead_vocals"] == "vocals"
    assert parents["vocals"] is None
    # Geçici dosya kalmamalı.
    assert sorted(p.name for p in out.iterdir()) == sorted(f"{n}.wav" for n in names)


@pytest.mark.parametrize("rate", [22050, 48000, 96000])
def test_stems_are_sample_aligned_after_resampling(engine, make_wav, tmp_path, rate):
    """Bant içi bir darbe, geri örneklenmiş kanalda aynı örnekte tepe yapmalı."""
    t = (np.arange(rate * 2) - rate) / rate
    pulse = np.exp(-((t / 0.004) ** 2)) * np.cos(2 * np.pi * 1200 * t) * 0.5
    path = make_wav(rate=rate, data=np.stack([pulse, pulse], 1).astype(np.float32))
    engine.separate(path, tmp_path / "out", SeparationOptions("balanced"))
    vocals = sf.read(tmp_path / "out" / "vocals.wav")[0][:, 0]
    lags = np.arange(-20, 21)
    middle = slice(rate - rate // 50, rate + rate // 50)
    scores = [np.dot(np.roll(vocals, -lag)[middle], pulse[middle]) for lag in lags]
    assert lags[int(np.argmax(scores))] == 0


@pytest.mark.parametrize("level", [0.001, 0.05, 1.0, 1.8])
def test_no_normalisation_or_clipping(engine, make_wav, tmp_path, level):
    """Kanal düzeyi kaynak düzeyiyle birebir orantılı kalmalı (0 dBFS üstünde de)."""
    reference = make_wav(level=0.3, name="ref.wav")
    scaled = make_wav(level=level, name="scaled.wav")
    engine.separate(reference, tmp_path / "a", SeparationOptions("balanced"))
    engine.separate(scaled, tmp_path / "b", SeparationOptions("balanced"))
    for name in MAIN_STEMS:
        a = sf.read(tmp_path / "a" / f"{name}.wav")[0] / 0.3
        b = sf.read(tmp_path / "b" / f"{name}.wav")[0] / level
        assert np.abs(a - b).max() < 1e-5, name


def test_silence(engine, make_wav, tmp_path):
    path = make_wav(data=np.zeros((44100, 2), dtype=np.float32))
    result = engine.separate(path, tmp_path / "out", FULL)
    assert len(result.stems) == 13
    assert all(s.silent and s.peak == 0 and s.rms_db == -120.0 for s in result.stems)
    assert result.reconstruction_error_db < -100
    assert result.warnings


def test_mp3_source_matches_decoded_length(engine, make_wav, tmp_path):
    wav = make_wav(3.1)
    mp3 = tmp_path / "şarkı 1.mp3"
    subprocess.run([paths.ffmpeg_exe(), "-v", "error", "-i", str(wav), "-b:a", "192k", str(mp3)],
                   check=True)  # fmt: skip
    decoded = ffmpeg_decode(mp3, 44100, 2)
    out = tmp_path / "out"
    result = engine.separate(mp3, out, SeparationOptions("fast"))
    assert result.source.codec == "mp3" and result.source.bit_depth is None
    mixed = total(out, MAIN_STEMS)
    assert mixed.shape == decoded.shape
    assert error_db(mixed, decoded) < -120


def test_surround_is_downmixed_with_warning(engine, make_wav, tmp_path):
    path = make_wav(1.0, channels=6)
    result = engine.separate(path, tmp_path / "out", SeparationOptions("fast"))
    assert sf.info(tmp_path / "out" / "vocals.wav").channels == 2
    assert any("6 kanallı" in w for w in result.warnings)


def test_progress_is_monotonic_and_moves_inside_passes(engine, make_wav, tmp_path):
    events = []
    engine.separate(make_wav(20.0), tmp_path / "out", FULL, progress=events.append)
    fractions = [e.fraction for e in events]
    assert fractions == sorted(fractions)
    assert fractions[0] < 0.1 and fractions[-1] == 1.0
    assert len({e.fraction for e in events if e.stage == "separate"}) >= 5
    stages = list(dict.fromkeys(e.stage for e in events))
    assert stages[:2] == ["decode", "separate"]
    assert {"split_drums", "split_vocals", "finalize"} <= set(stages)


@pytest.mark.parametrize("stage", ["decode", "separate", "finalize", "split_drums"])
def test_cancel_raises_and_cleans_up(engine, make_wav, tmp_path, stage):
    cancel = threading.Event()

    def stop(event):
        if event.stage == stage:
            cancel.set()

    with pytest.raises(JobCancelled):
        engine.separate(make_wav(), tmp_path / "out", FULL, progress=stop, cancel=cancel)
    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("fail_at", [None, "decode", "separate", "finalize", "split_drums"])
def test_scratch_files_are_closed_before_removal(engine, make_wav, tmp_path, monkeypatch, fail_at):
    """Windows açık/eşlenmiş dosyayı sildirmez: silme anında hiçbir eşleme açık olmamalı."""
    still_open = []

    def checked_remove(targets):
        gc.collect()
        still_open.append(len(scratch.live_maps))
        scratch.remove(targets)

    monkeypatch.setattr(pipeline, "remove", checked_remove)
    cancel = threading.Event()

    def progress(event):
        if event.stage == fail_at:
            cancel.set()

    args = (make_wav(rate=48000), tmp_path / "out", FULL, progress, cancel)
    if fail_at is None:
        engine.separate(*args)
    else:
        with pytest.raises(JobCancelled):
            engine.separate(*args)
    assert still_open == [0]


def test_spaces_and_non_ascii_paths(engine, make_wav, tmp_path):
    folder = tmp_path / "Çağrı Müzik klasörü"
    folder.mkdir()
    song = folder / "şarkı (1) – İĞÜ 音楽 %20 'x' & y.wav"
    shutil.copy(make_wav(1.0), song)
    assert engine.probe(song).channels == 2
    result = engine.separate(song, folder / "çıktı dosyaları", SeparationOptions("fast"))
    assert result.reconstruction_error_db < -120
    for fmt in ("wav", "mp3", "m4a", "ogg", "flac"):
        options = ExportOptions(format=fmt, base_name=song.stem)
        written = engine.export(result.stems, folder / "dışa aktarım", options)
        assert len(written) == 6 and all(p.stat().st_size > 500 for p in written)
        assert engine.probe(written[0]).duration == pytest.approx(1.0, abs=0.1)
    assert len(engine.peaks(result.stems[0].path, 10)) == 10


def test_fake_backend_is_fast_deterministic_and_distinct(engine, make_wav, tmp_path):
    path = make_wav(10.0)
    started = time.perf_counter()
    engine.separate(path, tmp_path / "a", SeparationOptions("studio"))
    assert time.perf_counter() - started < 5  # tipik < 1 sn; yüklü makineye pay
    engine.separate(path, tmp_path / "b", SeparationOptions("studio"))
    audio = {}
    for name in MAIN_STEMS:
        audio[name] = sf.read(tmp_path / "a" / f"{name}.wav")[0]
        assert np.array_equal(audio[name], sf.read(tmp_path / "b" / f"{name}.wav")[0])
        assert audio[name].std() > 1e-3
    for i, a in enumerate(MAIN_STEMS):
        for b in MAIN_STEMS[i + 1 :]:
            corr = np.corrcoef(audio[a][:, 0], audio[b][:, 0])[0, 1]
            assert abs(corr) < 0.75, (a, b)


def test_bad_inputs(engine, tmp_path):
    text = tmp_path / "metin.wav"
    text.write_text("bu bir ses dosyası değil", encoding="utf-8")
    noise = tmp_path / "rastgele.mp3"
    noise.write_bytes(np.random.default_rng(0).bytes(300_000))
    for path in (text, noise, tmp_path / "yok.wav"):
        with pytest.raises(AudioDecodeError):
            engine.probe(path)
    with pytest.raises(ValueError, match="ön ayar"):
        engine.separate(text, tmp_path / "out", SeparationOptions("yok"))


def test_probe_and_presets(engine, make_wav):
    info = engine.probe(make_wav(1.0, 48000, 1, subtype="PCM_24"))
    assert (info.sample_rate, info.channels, info.bit_depth) == (48000, 1, 24)
    assert info.duration == pytest.approx(1.0)
    presets = engine.list_presets()
    assert [p.id for p in presets] == ["fast", "balanced", "studio"]
    assert all(p.stems == MAIN_STEMS and p.models for p in presets)


def test_get_engine_uses_environment(monkeypatch):
    monkeypatch.setenv("STEMLAB_BACKEND", "fake")
    get_engine.cache_clear()
    try:
        assert get_engine() is get_engine()
        assert get_engine().device_info()["backend"] == "fake"
    finally:
        get_engine.cache_clear()


def test_peaks(engine, make_wav):
    data = np.zeros((1000, 2), dtype=np.float32)
    data[250, 1] = -0.5
    data[999, 0] = 1.5
    path = make_wav(data=data)
    peaks = engine.peaks(path, 10)
    assert len(peaks) == 10
    assert peaks[2] == 0.5 and peaks[9] == 1.0 and sum(peaks) == 1.5
    assert len(engine.peaks(path, 3000)) == 3000
