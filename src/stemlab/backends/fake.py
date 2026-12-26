"""Model gerektirmeyen, deterministik test motoru.

Her "kanal" miksin sabit bir frekans bandıdır. Amaç ayırma kalitesi değil, sunucu ve
arayüzün gerçek motorla aynı kurallara (hizalama, toplam = miks) uyan, kulakla
ayırt edilebilen kanallarla denenebilmesidir.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..models import MODELS
from .base import MODEL_SAMPLE_RATE, FractionCallback, MessageCallback, run_chunked

# Kanal → geçirilen bantlar (Hz) ve kazanç. Toplamları 1'in altındadır; kalan
# kısım artık kanala (other / cymbals / backing_vocals / other_rest) düşer.
_BANDS: dict[str, list[tuple[float, float, float]]] = {
    "bass": [(80, 180, 0.9)],
    "piano": [(180, 420, 0.8)],
    "vocals": [(420, 1500, 0.9)],
    "guitar": [(2400, 5000, 0.7)],
    "drums": [(0, 80, 0.95), (5000, 11000, 0.95), (13000, 30000, 0.95)],
    "other": [],
    "kick": [(0, 80, 1.0)],
    "snare": [(5000, 6500, 0.9)],
    "toms": [(6500, 7500, 0.9)],
    "hihat": [(10000, 30000, 0.9)],
    "cymbals": [],
    "lead_vocals": [(420, 1500, 0.8)],
    "backing_vocals": [],
    # "other" ana kanalların bıraktığı kalıntıdır; kalan bantlar other_rest kanalına düşer.
    "wind": [(1500, 2100, 0.95)],
    "strings": [(2400, 5000, 0.95)],
    "organ": [(11000, 13000, 0.95)],
}
_CHUNK = 1 << 17


def _mask(stem: str, freqs: np.ndarray) -> np.ndarray:
    gain = np.zeros_like(freqs)
    for low, high, amount in _BANDS[stem]:
        gain[(freqs >= low) & (freqs < high)] = amount
    # Çınlamayı azaltmak için bant kenarlarını yumuşat.
    kernel = np.hanning(33)
    return np.convolve(gain, kernel / kernel.sum(), mode="same").astype(np.float32)


class FakeBackend:
    name = "fake"

    def resolve_device(self, requested: str) -> str:
        return "cpu"

    def device_name(self, device: str) -> str:
        return "Test motoru (model yok)"

    def run(
        self,
        model: str,
        mix: np.ndarray,
        workdir: Path,
        *,
        device: str = "cpu",
        overlap: int | None = None,
        progress: FractionCallback | None = None,
        notify: MessageCallback | None = None,
        cancel: threading.Event | None = None,
        on_invalid: MessageCallback | None = None,
    ) -> dict[str, np.ndarray]:
        stems = list(MODELS[model].stems)
        masks: dict[int, np.ndarray] = {}

        def infer(part: np.ndarray) -> np.ndarray:
            size = part.shape[1]
            if size not in masks:
                freqs = np.fft.rfftfreq(size, 1 / MODEL_SAMPLE_RATE)
                masks[size] = np.stack([_mask(stem, freqs) for stem in stems])[:, None, :]
            spectrum = np.fft.rfft(part, axis=1)[None]
            return np.fft.irfft(spectrum * masks[size], n=size, axis=2).astype(np.float32)

        return run_chunked(
            mix, stems, infer, workdir,
            chunk=_CHUNK, overlap=2, progress=progress, cancel=cancel, on_invalid=on_invalid,
        )  # fmt: skip

    def release(self) -> None:
        pass
