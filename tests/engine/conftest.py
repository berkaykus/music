from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from engine_signals import music

from stemlab.backends.fake import FakeBackend
from stemlab.engine import StemEngine


@pytest.fixture
def engine() -> StemEngine:
    return StemEngine(FakeBackend())


@pytest.fixture
def make_wav(tmp_path: Path):
    def make(
        seconds: float = 2.0,
        rate: int = 44100,
        channels: int = 2,
        level: float = 0.3,
        name: str = "kaynak.wav",
        data: np.ndarray | None = None,
        subtype: str = "FLOAT",
    ) -> Path:
        path = tmp_path / name
        samples = music(seconds, rate, channels, level) if data is None else data
        sf.write(path, samples, rate, subtype=subtype)
        return path

    return make
