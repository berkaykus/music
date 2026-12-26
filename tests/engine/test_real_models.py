"""Gerçek modellerle uçtan uca denemeler (modelleri indirir, CPU'da dakikalar sürer).

Çalıştırma: ``pytest -m slow tests/engine``
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from stemlab.backends import create_backend
from stemlab.engine import StemEngine
from stemlab.types import MAIN_STEMS, SeparationOptions

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_engine():
    pytest.importorskip("audio_separator")
    return StemEngine(create_backend("audio-separator"))


def read_sum(out, names):
    return sum(sf.read(out / f"{n}.wav", dtype="float64", always_2d=True)[0] for n in names)


@pytest.mark.parametrize("preset", ["fast", "balanced", "studio"])
def test_preset_end_to_end(real_engine, make_wav, tmp_path, preset):
    path = make_wav(3.0, 48000, 1)
    out = tmp_path / "out"
    options = SeparationOptions(preset, split_drums=True, split_vocals=True, split_other=True)
    result = real_engine.separate(path, out, options)
    source = sf.read(path, dtype="float64", always_2d=True)[0]
    assert np.abs(read_sum(out, MAIN_STEMS) - source).max() < 1e-5
    assert result.reconstruction_error_db < -100
    names = [s.name for s in result.stems if s.parent != "other"]
    assert len(names) == 13


def test_gain_is_preserved(real_engine, make_wav, tmp_path):
    """Kısık ve 0 dBFS üstü girişte kanal düzeyi girişle orantılı kalmalı."""
    levels = {"a": 0.25, "quiet": 0.25 / 64, "hot": 2.0}
    stems = {}
    for name, level in levels.items():
        path = make_wav(3.0, level=level, name=f"{name}.wav")
        real_engine.separate(path, tmp_path / name, SeparationOptions("fast"))
        stems[name] = {
            s: sf.read(tmp_path / name / f"{s}.wav")[0] / level for s in MAIN_STEMS
        }  # fmt: skip
    for name in ("quiet", "hot"):
        for stem in MAIN_STEMS:
            assert np.abs(stems[name][stem] - stems["a"][stem]).max() < 1e-4
