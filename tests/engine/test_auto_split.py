"""Otomatik bölme ve "diğer" kanalının enstrümanlara ayrılması."""

from __future__ import annotations

import dataclasses
import threading

import numpy as np
import pytest
import soundfile as sf
from engine_signals import music, needs_ffmpeg

from stemlab.backends.fake import FakeBackend
from stemlab.backends.sharing import share
from stemlab.engine import StemEngine
from stemlab.presets import SPLITS
from stemlab.types import (
    MAIN_STEMS,
    SUBSTEM_PARENTS,
    JobCancelled,
    SeparationOptions,
)

AUTO = SeparationOptions("fast", auto_split=True)
OTHER = SeparationOptions("fast", split_other=True)


class Recorder(FakeBackend):
    def __init__(self) -> None:
        self.models: list[str] = []

    def run(self, model, *args, **kwargs):
        self.models.append(model)
        return super().run(model, *args, **kwargs)


def tone(freq: float, seconds: float = 3.0, level: float = 0.3) -> np.ndarray:
    t = np.arange(round(seconds * 44100)) / 44100
    return np.repeat((level * np.sin(2 * np.pi * freq * t))[:, None], 2, axis=1).astype(np.float32)


def read(path) -> np.ndarray:
    return sf.read(path, dtype="float64", always_2d=True)[0]


def check_sums(result) -> None:
    """Her üst kanal, alt kanallarının toplamına eşit olmalı; adlar ve sıra sözleşmeye uymalı."""
    main = {s.name: s for s in result.stems if s.parent is None}
    assert tuple(main) == MAIN_STEMS
    for parent, stem in main.items():
        children = [s for s in result.stems if s.parent == parent]
        if not children:
            continue
        assert all(SUBSTEM_PARENTS[s.name] == parent for s in children)
        assert children[-1].name == next(s for s in SPLITS if s.parent == parent).names[-1]
        total = sum(read(s.path) for s in children)
        assert np.abs(total - read(stem.path)).max() < 1e-6


@needs_ffmpeg
@pytest.mark.parametrize("preset", ["fast", "balanced", "studio"])
def test_auto_splits_everything_present(make_wav, tmp_path, preset):
    backend = Recorder()
    # Otomatik kip vokali ve diğer kanalını kendisi böler; davul ayrıca istenir.
    options = SeparationOptions(preset, split_drums=True, auto_split=True)
    result = StemEngine(backend).separate(make_wav(3.0, 48000), tmp_path / "out", options)
    check_sums(result)
    assert backend.models[-3:] == ["drumsep", "karaoke", "instruments"]
    assert {s.parent for s in result.stems} == {None, "drums", "vocals", "other"}
    assert result.reconstruction_error_db < -120
    names = [s.name for s in result.stems if s.parent == "other"]
    assert names == ["wind", "strings", "organ", "other_rest"]
    # Yazılmayan kanal için dosya da kalmamalı.
    written = {p.stem for p in (tmp_path / "out").iterdir()}
    assert written == {s.name for s in result.stems}


@needs_ffmpeg
def test_auto_keeps_drums_whole_unless_asked(make_wav, tmp_path):
    backend = Recorder()
    result = StemEngine(backend).separate(make_wav(3.0), tmp_path / "out", AUTO)
    check_sums(result)
    assert "drumsep" not in backend.models
    assert {s.parent for s in result.stems} == {None, "vocals", "other"}


@needs_ffmpeg
def test_auto_skips_silent_parents(make_wav, tmp_path):
    """Davulsuz ve vokalsiz parça: onların alt ayırma modelleri hiç çalışmaz."""

    class NoDrumsNoVocals(Recorder):
        def run(self, model, *args, **kwargs):
            result = super().run(model, *args, **kwargs)
            for name in {"drums", "vocals"} & set(result):
                result[name][:] = 0
            return result

    backend, events = NoDrumsNoVocals(), []
    result = StemEngine(backend).separate(make_wav(3.0), tmp_path / "out", AUTO, events.append)
    skipped = {s.name for s in result.stems if s.silent}
    assert skipped == {"drums", "vocals"}
    assert backend.models == ["htdemucs_6s", "instruments"]
    assert not {s.parent for s in result.stems} & skipped
    fractions = [e.fraction for e in events]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert not {"split_drums", "split_vocals"} & {e.stage for e in events}


@needs_ffmpeg
def test_auto_on_silence_runs_nothing(make_wav, tmp_path):
    backend = Recorder()
    source = make_wav(data=np.zeros((44100, 2), dtype=np.float32))
    result = StemEngine(backend).separate(source, tmp_path / "out", AUTO)
    assert backend.models == []
    assert [s.name for s in result.stems] == list(MAIN_STEMS)


@needs_ffmpeg
def test_auto_progress(make_wav, tmp_path):
    events = []
    options = dataclasses.replace(AUTO, split_drums=True)
    StemEngine(FakeBackend()).separate(make_wav(20.0), tmp_path / "out", options, events.append)
    fractions = [e.fraction for e in events]
    assert fractions == sorted(fractions)
    assert fractions[0] < 0.1 and fractions[-1] == 1.0 and max(fractions[:-1]) < 1.0
    stages = list(dict.fromkeys(e.stage for e in events))
    assert [s for s in stages if s.startswith("split_")] == [
        "split_drums", "split_vocals", "split_other"
    ]  # fmt: skip


@needs_ffmpeg
@pytest.mark.parametrize("stage", ["separate", "split_vocals", "split_other"])
def test_auto_cancel(make_wav, tmp_path, stage):
    cancel = threading.Event()

    def stop(event):
        if event.stage == stage:
            cancel.set()

    with pytest.raises(JobCancelled):
        StemEngine(FakeBackend()).separate(make_wav(), tmp_path / "out", AUTO, stop, cancel)
    assert list((tmp_path / "out").iterdir()) == []


@needs_ffmpeg
def test_split_other_alone(make_wav, tmp_path):
    result = StemEngine(FakeBackend()).separate(make_wav(3.0), tmp_path / "out", OTHER)
    check_sums(result)
    assert {s.parent for s in result.stems} == {None, "other"}
    first = [read(s.path) for s in result.stems]
    again = StemEngine(FakeBackend()).separate(make_wav(3.0), tmp_path / "again", OTHER)
    for a, stem in zip(first, again.stems, strict=True):
        assert np.array_equal(a, read(stem.path))


@needs_ffmpeg
def test_main_stems_do_not_depend_on_splits(make_wav, tmp_path):
    source, engine = make_wav(3.0), StemEngine(FakeBackend())
    engine.separate(source, tmp_path / "plain", SeparationOptions("balanced"))
    engine.separate(source, tmp_path / "auto", SeparationOptions("balanced", auto_split=True))
    for name in MAIN_STEMS:
        a, b = (tmp_path / folder / f"{name}.wav" for folder in ("plain", "auto"))
        assert np.array_equal(read(a), read(b))


@needs_ffmpeg
def test_absent_instrument_stays_in_the_remainder(make_wav, tmp_path):
    """Bulunmayan orgun kanalı yok; o banttaki ses artık alt kanalda duruyor."""

    class NoOrgan(FakeBackend):
        def run(self, model, *args, **kwargs):
            result = super().run(model, *args, **kwargs)
            if "organ" in result:
                result["organ"][:] *= 0.01
            return result

    result = StemEngine(NoOrgan()).separate(make_wav(3.0), tmp_path / "out", OTHER)
    check_sums(result)
    names = [s.name for s in result.stems if s.parent == "other"]
    assert names == ["wind", "strings", "other_rest"]
    levels = {}
    for name in ("other", "other_rest"):
        spectrum = np.abs(np.fft.rfft(read(tmp_path / "out" / f"{name}.wav")[:, 0]))
        band = slice(11500 * 3, 12500 * 3)
        levels[name] = np.square(spectrum[band]).sum()
    assert levels["other_rest"] == pytest.approx(levels["other"], rel=0.05)


@needs_ffmpeg
def test_short_blip_is_not_an_instrument(make_wav, tmp_path):
    """Modelin tek bir ana takılıp verdiği ses kanal açmaz; sürekli ses açar."""

    class Blip(FakeBackend):
        seconds = 0.5

        def run(self, model, *args, **kwargs):
            result = super().run(model, *args, **kwargs)
            if model == "instruments":
                for estimate in result.values():
                    estimate[:, round(self.seconds * 44100) :] = 0
            return result

    source = make_wav(12.0)
    backend = Blip()
    result = StemEngine(backend).separate(source, tmp_path / "a", OTHER)
    assert [s.name for s in result.stems] == list(MAIN_STEMS)
    backend.seconds = 4.0
    result = StemEngine(backend).separate(source, tmp_path / "b", OTHER)
    assert "wind" in [s.name for s in result.stems]


@needs_ffmpeg
def test_no_detected_instrument_means_no_children(make_wav, tmp_path):
    class Nothing(FakeBackend):
        def run(self, model, *args, **kwargs):
            result = super().run(model, *args, **kwargs)
            if model == "instruments":
                for estimate in result.values():
                    estimate[:] *= 1e-4
            return result

    result = StemEngine(Nothing()).separate(make_wav(3.0), tmp_path / "out", OTHER)
    assert [s.name for s in result.stems] == list(MAIN_STEMS)


@needs_ffmpeg
def test_auto_drops_absent_drum_parts(make_wav, tmp_path):
    """Bulunmayan parça yazılmaz; açıkça istenen bölmede ise beş parça da yazılır."""

    class NoToms(FakeBackend):
        def run(self, model, *args, **kwargs):
            result = super().run(model, *args, **kwargs)
            if "toms" in result:
                result["toms"][:] = 0
            return result

    result = StemEngine(NoToms()).separate(
        make_wav(3.0), tmp_path / "a", dataclasses.replace(AUTO, split_drums=True)
    )
    check_sums(result)
    drums = [s.name for s in result.stems if s.parent == "drums"]
    assert drums == ["kick", "snare", "hihat", "cymbals"]
    options = SeparationOptions("fast", split_drums=True)
    result = StemEngine(NoToms()).separate(make_wav(3.0), tmp_path / "b", options)
    assert [s.name for s in result.stems if s.parent == "drums"] == [
        "kick",
        "snare",
        "toms",
        "hihat",
        "cymbals",
    ]


@needs_ffmpeg
@pytest.mark.parametrize("share_of_lead, split", [(1.0, False), (0.7, True)])
def test_auto_vocals_without_backing_are_not_split(make_wav, tmp_path, share_of_lead, split):
    class Lead(FakeBackend):
        def run(self, model, mix, *args, **kwargs):
            result = super().run(model, mix, *args, **kwargs)
            if model == "karaoke":
                result["lead_vocals"][:] = mix * share_of_lead
            return result

    result = StemEngine(Lead()).separate(make_wav(3.0), tmp_path / "out", AUTO)
    check_sums(result)
    names = [s.name for s in result.stems if s.parent == "vocals"]
    assert names == (["lead_vocals", "backing_vocals"] if split else [])


# -- paylaştırma ----------------------------------------------------------------------------


def test_share_with_one_full_estimate_returns_the_source(tmp_path):
    source = music(3.21, 44100, 2).T.copy()
    result = share(source, {"a": source}, tmp_path)
    assert np.abs(result["a"] - source).max() < 1e-6


@pytest.mark.parametrize("length", [1, 700, 2048, 300_000])
def test_share_never_counts_twice(tmp_path, length):
    """İki çıkış da aynı sesi verirse ses yarı yarıya bölünür; artıkta ters kopya kalmaz."""
    source = music(7.0, 44100, 2).T[:, :length].copy()
    result = share(source, {"a": source, "b": source.copy()}, tmp_path)
    assert np.abs(result["a"] - source / 2).max() < 1e-6
    assert np.abs(result["a"] + result["b"] - source).max() < 1e-6


def test_share_limits_inverted_and_oversized_estimates(tmp_path):
    source = music(3.0, 44100, 2).T.copy()
    assert np.abs(share(source, {"ters": -source}, tmp_path)["ters"]).max() < 1e-6
    assert np.abs(share(source, {"iki kat": 2 * source}, tmp_path)["iki kat"] - source).max() < 1e-6


def test_share_remainder_is_never_louder_than_the_source(tmp_path):
    """Kestirimler ne kadar yanlış olursa olsun artık kanala ses eklenmez."""
    source = music(3.0, 44100, 2).T.copy()
    rng = np.random.default_rng(5)
    wrong = {n: (0.3 * rng.standard_normal(source.shape)).astype(np.float32) for n in "abc"}
    result = share(source, wrong, tmp_path)
    remainder = source - sum(result.values())
    assert np.square(remainder).sum() <= np.square(source).sum() * 1.001


def test_share_separates_disjoint_parts(tmp_path):
    a, b = tone(300).T.copy(), tone(3000).T.copy()
    result = share(a + b, {"a": a, "b": b}, tmp_path)
    inner = slice(4096, -4096)
    assert np.abs(result["a"] - a)[:, inner].max() < 1e-3
    assert np.abs(result["b"] - b)[:, inner].max() < 1e-3


def test_share_cancel(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        share(np.ones((2, 5000), np.float32), {"a": np.ones((2, 5000), np.float32)}, tmp_path,
              cancel)  # fmt: skip
