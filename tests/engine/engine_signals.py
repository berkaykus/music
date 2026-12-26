"""Motor testlerinin ortak sinyal yardımcıları."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from stemlab import paths

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which(paths.ffmpeg_exe()) and shutil.which(paths.ffprobe_exe())),
    reason="ffmpeg/ffprobe kurulu değil",
)


def music(seconds: float, rate: int, channels: int, level: float = 0.3) -> np.ndarray:
    """Bütün bantlarda enerji taşıyan, kanalları farklı deneme sinyali."""
    t = np.arange(round(seconds * rate)) / rate
    rng = np.random.default_rng(7)
    out = np.zeros((len(t), channels))
    for c in range(channels):
        for freq in (55, 120, 300, 700, 1800, 3200, 5800, 7000, 9200, 12000, 19000):
            if freq < rate / 2:
                out[:, c] += np.sin(2 * np.pi * freq * t + c + freq) / 11
        out[:, c] += 0.05 * rng.standard_normal(len(t))
    return (out * level / np.abs(out).max()).astype(np.float32) if len(t) else out


def ffmpeg_decode(path: Path, rate: int, channels: int) -> np.ndarray:
    raw = subprocess.run(
        [paths.ffmpeg_exe(), "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", str(channels),
         "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype="<f4").reshape(-1, channels)
