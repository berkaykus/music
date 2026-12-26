"""Hasarlı kaynaklar, geçersiz model çıktısı, disk yeri ve dosya güvenliği."""

from __future__ import annotations

import errno
import struct
import subprocess
import sys
import threading
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from engine_signals import music, needs_ffmpeg

from stemlab import audio, export, paths, pipeline
from stemlab.backends import audio_separator_backend as real_backend
from stemlab.backends.base import run_chunked
from stemlab.backends.fake import FakeBackend
from stemlab.engine import StemEngine
from stemlab.scratch import DiskSpaceError
from stemlab.types import MAIN_STEMS, ExportOptions, JobCancelled, SeparationOptions, StemFile

FAST = SeparationOptions("fast")


def encode(source: Path, target: Path, *options: str) -> Path:
    subprocess.run(
        [paths.ffmpeg_exe(), "-v", "error", "-y", "-i", str(source), *options, str(target)],
        check=True,
    )
    return target


def wavex(path: Path, data: np.ndarray, mask: int) -> Path:
    channels, raw = data.shape[1], data.astype("<f4").tobytes()
    fmt = struct.pack(
        "<HHIIHHHHI", 0xFFFE, channels, 44100, 44100 * 4 * channels, 4 * channels, 32, 22, 32, mask
    ) + bytes.fromhex("0300000000001000800000aa00389b71")
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(raw)) + raw
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def read_sum(result) -> np.ndarray:
    return sum(sf.read(s.path, always_2d=True)[0] for s in result.stems if s.parent is None)


# -- hasarlı kaynak ----------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("extension", ["wav", "flac", "mp3", "m4a", "ogg"])
def test_intact_files_have_no_warnings(engine, make_wav, tmp_path, extension):
    source = make_wav(seconds=6, subtype="PCM_24")
    if extension != "wav":
        source = encode(source, tmp_path / f"a.{extension}")
    result = engine.separate(source, tmp_path / "out", FAST)
    assert result.warnings == []


@needs_ffmpeg
@pytest.mark.parametrize("extension", ["wav", "flac"])
def test_lossless_decode_is_bit_exact(make_wav, tmp_path, extension):
    source = make_wav(seconds=6, subtype="PCM_24")
    expected = sf.read(source, dtype="float32")[0]
    if extension != "wav":
        source = encode(source, tmp_path / f"a.{extension}")
    decoded, _ = audio.decode(source, audio.probe_details(source), tmp_path)
    assert np.array_equal(decoded, expected)


def damage_reported(result, original, exact: bool = True) -> str:
    """Hasarlı kaynak hiçbir ffmpeg sürümünde sessizce geçmemeli.

    ffmpeg sürümüne göre iki sonuç da kabul edilir: boşluk sessizlikle doldurulur (hiza
    korunur) ya da doldurulamaz ama eksik süre uyarıyla bildirilir.
    """
    total = read_sum(result)
    assert len(result.warnings) == 1, result.warnings
    warning = result.warnings[0]
    if "sessizlikle dolduruldu" in warning:
        if exact:
            assert total.shape == original.shape
            assert np.abs(total[-44100:] - original[-44100:]).max() < 1e-5  # hiza korunur
        return "filled"
    assert "hasarlı ya da eksik" in warning, warning
    assert total.shape[0] < original.shape[0]
    return "reported"


@needs_ffmpeg
def test_corrupt_section_never_passes_silently(engine, make_wav, tmp_path):
    wav = make_wav(seconds=10, subtype="PCM_16")
    flac = encode(wav, tmp_path / "a.flac")
    data = bytearray(flac.read_bytes())
    middle = len(data) // 2
    data[middle : middle + 2000] = np.random.default_rng(0).bytes(2000)
    flac.write_bytes(data)
    result = engine.separate(flac, tmp_path / "out", FAST)
    damage_reported(result, sf.read(wav)[0])


@needs_ffmpeg
@pytest.mark.parametrize("extension", ["wav", "flac", "mp3"])
def test_truncated_file_warns(engine, make_wav, tmp_path, extension):
    source = make_wav(seconds=10, subtype="PCM_16")
    if extension != "wav":
        source = encode(source, tmp_path / f"a.{extension}")
    source.write_bytes(source.read_bytes()[: source.stat().st_size // 2])
    result = engine.separate(source, tmp_path / "out", FAST)
    assert "beklenen süre 10,0 sn, çözülen" in result.warnings[0]


@needs_ffmpeg
@pytest.mark.parametrize("size, warned", [(1000, True), (0, False), (0xFFFFFFFF, False)])
def test_wrong_wav_header_size(engine, make_wav, tmp_path, size, warned):
    source = make_wav(seconds=4, subtype="PCM_16")
    data = bytearray(source.read_bytes())
    position = data.index(b"data") + 4
    data[position : position + 4] = struct.pack("<I", size)
    source.write_bytes(data)
    assert engine.probe(source).duration == pytest.approx(4)
    result = engine.separate(source, tmp_path / "out", FAST)
    assert result.source.duration == pytest.approx(4)
    assert [("üstbilgisindeki" in w) for w in result.warnings] == [True] * warned


def test_wav_trailing_chunks_are_not_audio(make_wav):
    source = make_wav(seconds=1, subtype="PCM_16")
    extra = b"bext" + struct.pack("<I", 400_000) + bytes(400_000)
    source.write_bytes(source.read_bytes() + extra)
    assert audio._wav_lengths(source) == (1.0, 1.0, False)


def packet_seconds(path: Path) -> float:
    """Dosyadaki ses paketlerinin toplam süresi (zaman damgası boşlukları sayılmaz)."""
    out = subprocess.run(
        [paths.ffprobe_exe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
         "packet=duration_time", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    values = (line.strip(",") for line in out.split())
    return sum(float(value) for value in values if value not in ("", "N/A"))


@needs_ffmpeg
def test_missing_timestamps_never_pass_silently(engine, make_wav, tmp_path):
    wav = make_wav(seconds=6)
    source = encode(wav, tmp_path / "a.mkv", "-af", "aselect='lt(t,2)+gt(t,4)'", "-c:a", "flac")
    packets = packet_seconds(source)
    if packets > 5.0:
        pytest.skip("bu ffmpeg sürümü kodlarken boşluğu kendisi dolduruyor")
    result = engine.separate(source, tmp_path / "out", FAST)
    version = subprocess.run(
        [paths.ffmpeg_exe(), "-version"], check=False, capture_output=True, text=True
    ).stdout.splitlines()[0]
    assert result.warnings, (
        f"uyarı yok: {version}; paketler {packets:.2f} sn, çözülen {result.source.duration:.2f} sn"
    )
    # Kapsayıcının zaman damgası çözünürlüğü (ms) uzunluğu birkaç örnek oynatır.
    if damage_reported(result, sf.read(wav)[0], exact=False) == "filled":
        assert result.source.duration == pytest.approx(6, abs=0.05)


def fake_decoder(monkeypatch, code: int, message: str) -> None:
    """Çıktının bir bölümünü yazıp hata koduyla biten ffmpeg."""
    script = (
        "import sys; p = sys.argv[-1]; p = p[5:] if p.startswith('file:') else p\n"
        f"open(p, 'wb').write(bytes(44100 * 8)); sys.stderr.write({message!r}); sys.exit({code})"
    )
    popen = subprocess.Popen
    monkeypatch.setattr(
        audio.subprocess,
        "Popen",
        lambda command, **kw: popen(
            [sys.executable, "-c", script, *command[1:]] if "pcm_f32le" in command else command,
            **kw,
        ),
    )


@needs_ffmpeg
def test_decoder_failure_is_an_error(engine, make_wav, tmp_path, monkeypatch):
    source = make_wav(seconds=4)
    fake_decoder(monkeypatch, 1, "[x @ 0x1] [error] bozuk veri\n")
    with pytest.raises(audio.AudioDecodeError, match=r"ilk 1,0 sn okunabildi.*bozuk veri"):
        engine.separate(source, tmp_path / "out", FAST)
    assert list((tmp_path / "out").iterdir()) == []


@needs_ffmpeg
def test_full_disk_while_decoding(engine, make_wav, tmp_path, monkeypatch):
    source = make_wav(seconds=4)
    fake_decoder(monkeypatch, 1, "[x] [error] Error writing: No space left on device\n")
    with pytest.raises(DiskSpaceError, match="^Diskte yer kalmadı") as caught:
        engine.separate(source, tmp_path / "out", FAST)
    assert caught.value.errno == errno.ENOSPC


@needs_ffmpeg
def test_cancel_during_decode(make_wav, tmp_path, monkeypatch):
    source = make_wav(seconds=1)
    popen, started = subprocess.Popen, []

    def slow(command, **kwargs):
        started.append(popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs))
        return started[-1]

    details = audio.probe_details(source)
    monkeypatch.setattr(audio.subprocess, "Popen", slow)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    with pytest.raises(JobCancelled):
        audio.decode(source, details, tmp_path, cancel)
    assert started[0].poll() is not None


def test_cancel_during_first_resample(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        pipeline._to_model_rate(np.zeros((48000, 2), np.float32), 48000, tmp_path, cancel)


# -- kaynak biçimleri ----------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("mask", [0, 0x3, 0x5, 0xC, 0x30, 0x600])
def test_stereo_ignores_speaker_labels(engine, tmp_path, mask):
    data = music(1, 44100, 2)
    result = engine.separate(wavex(tmp_path / "m.wav", data, mask), tmp_path / "out", FAST)
    assert np.abs(read_sum(result) - data).max() < 1e-6
    assert result.warnings == []


@needs_ffmpeg
@pytest.mark.parametrize("channels, mask", [(6, 0x3F), (7, 0x7F), (9, 0), (9, 0x67F)])
def test_many_channels_are_downmixed(engine, tmp_path, channels, mask):
    source = wavex(tmp_path / "m.wav", music(1, 44100, channels), mask)
    result = engine.separate(source, tmp_path / "out", FAST)
    assert result.source.duration == pytest.approx(1)
    assert np.abs(read_sum(result)).max() > 0.01
    assert result.warnings[0].startswith(f"Kaynak {channels} kanallı")


@needs_ffmpeg
def test_second_audio_stream_is_reported(engine, make_wav, tmp_path):
    first = make_wav(seconds=2)
    second = make_wav(seconds=4, name="b.wav")
    target = tmp_path / "a.mkv"
    encode(first, target, "-i", str(second), "-map", "0:a", "-map", "1:a", "-c:a", "flac")
    result = engine.separate(target, tmp_path / "out", FAST)
    assert result.source.duration == pytest.approx(2, abs=0.01)
    assert result.warnings == ["Dosyada 2 ses akışı var; yalnızca birincisi işlendi."]


@needs_ffmpeg
def test_invalid_source_samples_are_reported(engine, make_wav, tmp_path):
    data = music(2, 44100, 2)
    data[1000:1010] = np.nan
    data[2000:2005] = np.inf
    result = engine.separate(make_wav(data=data), tmp_path / "out", FAST)
    assert "30 geçersiz örnek" in result.warnings[0]
    assert np.isfinite(read_sum(result)).all()


# -- geçersiz model çıktısı ------------------------------------------------------------


@needs_ffmpeg
def test_invalid_model_output(make_wav, tmp_path):
    class Broken(FakeBackend):
        def run(self, *args, **kwargs):
            result = super().run(*args, **kwargs)
            result["vocals"][:, 1000:5000] = np.nan
            return result

    source = make_wav(seconds=2)
    result = StemEngine(Broken()).separate(source, tmp_path / "out", FAST)
    assert len(result.warnings) == 1
    assert result.warnings[0].startswith("vocals: model bu kanalın bir bölümünde geçersiz")
    assert np.abs(read_sum(result) - sf.read(source)[0]).max() < 1e-6
    assert all(np.isfinite([s.peak, s.rms_db]).all() for s in result.stems)
    assert result.reconstruction_error_db < -120


def test_invalid_chunk_is_silenced_only_there(tmp_path):
    mix = np.ones((2, 1000), np.float32)
    calls, reported = [], []

    def infer(part):
        calls.append(1)
        out = np.stack([part, part])
        if len(calls) == 2:
            out[1, 0, 5] = np.inf
        return out

    result = run_chunked(
        mix, ["a", "b"], infer, tmp_path, chunk=100, overlap=2, on_invalid=reported.append
    )
    assert reported == ["b"]
    assert np.allclose(result["a"], 1)
    assert np.isfinite(result["b"]).all()
    assert np.allclose(result["b"][:, 200:], 1)
    assert result["b"][0, 100] < 0.9


def test_measurements_tolerate_invalid_values(tmp_path):
    meter = audio.Meter(44100)
    meter.add(np.array([[np.nan], [0.5], [np.inf]], np.float32))
    assert meter.peak == 0.5
    assert np.isfinite(meter.rms_db)
    assert export.quantize(np.array([[np.nan, 0.5]]), 16).tolist() == [[0, 16384]]
    bad = np.zeros((10, 1), np.float32)
    bad[3] = np.nan
    sf.write(tmp_path / "x.wav", bad, 44100, subtype="FLOAT")
    stem = StemFile("other", tmp_path / "x.wav", None, 0, 0, False)
    assert pipeline._reconstruction_error_db([stem], np.zeros((10, 1), np.float32)) == np.inf


# -- Demucs ölçeklemesi ------------------------------------------------------------------


def test_demucs_ignores_dc_and_padding(tmp_path):
    """Kısa parçada model, DC kayması olsa da ortalaması sıfır giriş ve sessiz dolgu görür."""
    torch = pytest.importorskip("torch")
    seen = []

    class Member(torch.nn.Module):
        segment, samplerate = 0.1, 44100

        def forward(self, x):
            seen.append(x.numpy().copy())
            return torch.stack([x, x], dim=1)

    bag = SimpleNamespace(models=[Member()], weights=[[1.0, 1.0]], sources=["drums", "bass"])
    instance = SimpleNamespace(_ensure_model_loaded=lambda: None, demucs_model_instance=bag)
    mix = np.random.default_rng(0).normal(0.3, 0.1, (2, 2000)).astype(np.float32)
    stems, infer, settings = real_backend.AudioSeparatorBackend._demucs(instance, mix, "cpu")
    run_chunked(mix, stems, infer, tmp_path, overlap=2, **settings)
    x = seen[0][0]
    assert x.shape == (2, 4410)
    assert np.abs(x[:, 2000:]).max() < 1e-5
    assert abs(x[:, :2000].mean()) < 1e-4
    assert np.std(x[:, :2000].mean(axis=0)) == pytest.approx(1, abs=1e-4)


def test_mono_stats_are_block_independent():
    mix = np.random.default_rng(1).normal(0.1, 0.2, (2, 5000)).astype(np.float32)
    mono = mix.mean(axis=0, dtype=np.float64)
    assert real_backend._mono_stats(mix, 77) == pytest.approx((mono.mean(), mono.std()))


# -- dosya güvenliği ve disk ---------------------------------------------------------------


@needs_ffmpeg
def test_failure_keeps_existing_files(engine, make_wav, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "vocals.wav").write_bytes(b"onceki")
    cancel = threading.Event()

    def progress(event):
        if event.stage == "split_vocals":
            cancel.set()

    with pytest.raises(JobCancelled):
        engine.separate(
            make_wav(), out, SeparationOptions("fast", split_vocals=True), progress, cancel
        )
    assert [p.name for p in out.iterdir()] == ["vocals.wav"]
    assert (out / "vocals.wav").read_bytes() == b"onceki"


@needs_ffmpeg
def test_input_is_never_overwritten(engine, make_wav, tmp_path):
    source = make_wav(name="vocals.wav")
    before = source.read_bytes()
    with pytest.raises(ValueError, match="kaynak dosyanın üzerine"):
        engine.separate(source, tmp_path, FAST)
    assert source.read_bytes() == before


@needs_ffmpeg
def test_low_disk_space_fails_early(engine, make_wav, tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda path: usage(10, 9, 1_000))
    with pytest.raises(DiskSpaceError, match="Diskte yeterli yer yok"):
        engine.separate(make_wav(), tmp_path / "out", FAST)
    assert list((tmp_path / "out").iterdir()) == []


@needs_ffmpeg
@pytest.mark.parametrize(
    "options, rate",
    [
        (SeparationOptions("fast"), 48000),
        (SeparationOptions("studio", split_drums=True, split_vocals=True), 44100),
        (SeparationOptions("studio", auto_split=True), 44100),
    ],
)
def test_scratch_estimate_covers_real_use(engine, make_wav, tmp_path, monkeypatch, options, rate):
    source = make_wav(seconds=5, rate=rate)
    used = []
    remove = pipeline.remove

    def measure(targets):
        # İş klasöründekiler ve oradan çıktı klasörüne taşınan kanallar.
        folder = tmp_path / "out"
        used.append(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()))
        remove(targets)

    monkeypatch.setattr(pipeline, "remove", measure)
    engine.separate(source, tmp_path / "out", options)
    estimate = pipeline.scratch_bytes(engine.probe(source), options)
    assert used[0] <= estimate * 1.01
    assert estimate <= used[0] * 1.5


# -- model indirme -------------------------------------------------------------------------


def test_stale_partial_downloads_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(real_backend, "_pid_alive", lambda pid: pid == 42)
    for name in ("a.ckpt.41.partial", "a.ckpt.42.partial", "b.partial", "a.ckpt"):
        (tmp_path / name).write_bytes(b"x")
    real_backend._remove_stale_downloads(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"a.ckpt.42.partial", "b.partial", "a.ckpt"}


def test_offline_model_download_message(tmp_path, monkeypatch):
    pytest.importorskip("audio_separator")
    requests = pytest.importorskip("requests")
    monkeypatch.setenv("STEMLAB_MODELS", str(tmp_path))

    def offline(name):
        raise requests.ConnectionError("no route")

    backend = real_backend.AudioSeparatorBackend()
    backend._separator = SimpleNamespace(model_instance=None, download_model_files=offline)
    with pytest.raises(RuntimeError, match="Model indirilemedi: .*internet bağlantısı"):
        backend.run("htdemucs_6s", np.zeros((2, 10), np.float32), tmp_path, device="cpu")


def test_main_stems_order():
    assert pipeline.stem_names(FAST) == list(MAIN_STEMS)
    assert pipeline.stem_names(SeparationOptions("fast", True, True))[-1] == "backing_vocals"


# -- dışa aktarma ----------------------------------------------------------------------------


@pytest.fixture
def stems(tmp_path):
    result = []
    for index, name in enumerate(MAIN_STEMS):
        path = tmp_path / f"{name}.wav"
        data = np.random.default_rng(index).normal(0, 0.05, (20000, 2)).astype(np.float32)
        sf.write(path, data, 96000, subtype="FLOAT")
        result.append(StemFile(name, path, None, 0.3, -26, False))
    return result


def test_dither_is_independent_and_reproducible(engine, stems, tmp_path):
    options = ExportOptions(bit_depth="16")
    first = engine.export(stems, tmp_path / "a", options)
    second = engine.export(stems, tmp_path / "b", options)
    noise = []
    for stem, path, again in zip(stems, first, second, strict=True):
        assert path.read_bytes() == again.read_bytes()
        noise.append((sf.read(path)[0] - sf.read(stem.path)[0]).ravel())
    correlation = np.corrcoef(noise) - np.eye(len(noise))
    assert np.abs(correlation).max() < 0.03


@pytest.mark.parametrize("limit", [audio.RIFF_LIMIT, 1000])
def test_multichannel_wav_has_no_speaker_labels(engine, stems, tmp_path, monkeypatch, limit):
    monkeypatch.setattr(audio, "RIFF_LIMIT", limit)  # küçük sınır: RF64 yolu
    [path] = engine.export(stems[:3], tmp_path / "o", ExportOptions(layout="multichannel"))
    data = path.read_bytes()
    fmt = data.index(b"fmt ") + 8
    assert data[fmt : fmt + 2] == b"\xfe\xff"
    assert data[fmt + 20 : fmt + 24] == bytes(4)
    assert sf.read(path)[0].shape == (20000, 6)


def test_multichannel_flac_warns(engine, stems, tmp_path):
    options = ExportOptions(format="flac", layout="multichannel")
    _, warnings = engine.export_with_warnings(stems[:3], tmp_path / "o", options)
    assert "surround" in warnings[0]


@needs_ffmpeg
@pytest.mark.parametrize(
    "options, text",
    [
        (ExportOptions(format="mp3"), "MP3 biçimi 96000 Hz'i desteklemiyor; 48000 Hz ile yazıldı."),
        (ExportOptions(format="flac", bit_depth="32f"), "24 bit yazıldı"),
        (ExportOptions(format="mp3", sample_rate=48000, bitrate_kbps=512), "320 kb/sn hedefiyle"),
        (ExportOptions(format="wav", bit_depth="32f"), None),
        (ExportOptions(format="mp3", sample_rate=48000), None),
    ],
)
def test_substitutions_are_reported(engine, stems, tmp_path, options, text):
    _, warnings = engine.export_with_warnings(stems[:1], tmp_path / "o", options)
    assert (text in warnings[0]) if text else warnings == []


@needs_ffmpeg
def test_ogg_bitrate_floor(engine, stems, tmp_path):
    with pytest.raises(ValueError, match="en az 48"):
        engine.export(stems[:1], tmp_path, ExportOptions(format="ogg", bitrate_kbps=40))
    for rate in (8000, 32000, 44100, 48000):
        options = ExportOptions(format="ogg", bitrate_kbps=48, sample_rate=rate)
        assert engine.export(stems[:1], tmp_path / "o", options)[0].stat().st_size > 0


def test_duplicate_stems_and_bad_gain(engine, stems, tmp_path):
    options = ExportOptions(bit_depth="32f", layout="mixdown")
    [path] = engine.export([stems[0], stems[0]], tmp_path / "o", options)
    assert np.array_equal(sf.read(path)[0], sf.read(stems[0].path)[0])
    options.gains_db = {"vocals": float("nan")}
    with pytest.raises(ValueError, match="sonlu"):
        engine.export(stems, tmp_path / "o", options)


def test_aiff_size_is_checked_before_separation(engine, make_wav):
    info = pipeline.replace(audio.AudioInfo(0, 96000, 2, "flac", 24), duration=4 * 3600.0)
    with pytest.raises(ValueError, match="AIFF"):
        export.check(["vocals"], ExportOptions(format="aiff"), info)
    export.check(["vocals"], ExportOptions(format="wav"), info)
