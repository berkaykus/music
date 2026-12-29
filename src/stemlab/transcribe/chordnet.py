"""Hazır eğitilmiş akor ağı: sesten, zaman çerçevesi başına akor olasılıkları.

Ağ, Jiang ve ark. (ISMIR 2019) büyük akor dağarcıklı modelinin üçüncü bir kişice ONNX'e
çevrilmiş hâlidir; dosyası ``models.CHORD_MODEL``'dedir. onnxruntime ile yalnız işlemcide
çalışır. Sonuç tek başına kullanılmaz, ``chords.py`` kendi ölçtüğü kromayla birleştirir.
``STEMLAB_BACKEND=fake`` iken ağın yerini ``standin.py`` alır, model indirilmez.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Callable

import numpy as np

from .. import paths
from ..backends.direct import fetch
from ..models import CHORD_MODEL
from ..types import JobCancelled
from .polyphonic import ModelUnavailable, default_threads
from .signal import librosa_module, mono

RATE = 22050
HOP = 512
FRAME_SECONDS = HOP / RATE
_LOWEST_HZ = 23.12465  # Fa#0
_BINS = slice(18, 270)  # ağın gördüğü 252 bölme (oktavda 36)
# Ağ, girdinin bütününe göre düzey ayarı yapar; şarkı bölünürse sonuç değişir. Yalnız 10
# dakikadan uzun kayıt, bellek (10 dakikada 1 GB) taşmasın diye eş parçalara ayrılır.
_WINDOW = 26000  # çerçeve
_MARGIN = 430  # parçaların kullanılmayan kenarı (10 saniye)

# Ağın bildiği akorlar: ad, ardından altı çıkışın (üçlü, bas, 7'li, 9'lu, 11'li, 13'lü) sınıfı.
# İlk ikisi köke göredir; aynı adın birden çok satırı çevrimlerdir. Sıra, modelle birlikte
# yayımlanan ``chords_lvc.json`` dosyasındakidir ve küçük olduğu için buraya yazılmıştır.
VOCABULARY = (
    ("min", 1, 10, 0, 0, 0, 0), ("min", 1, 2, 0, 0, 0, 0), ("maj", 0, 10, 0, 0, 0, 0),
    ("maj", 0, 2, 0, 0, 0, 0), ("7sus4", 2, 0, 2, 0, 0, 0), ("sus2", 3, 0, 0, 0, 0, 0),
    ("sus4", 2, 0, 0, 0, 0, 0), ("9", 0, 0, 2, 1, 1, 1), ("9", 0, 0, 2, 1, 1, 0),
    ("m9", 1, 0, 2, 1, 0, 0), ("9", 0, 0, 2, 1, 0, 0), ("maj9", 0, 0, 1, 1, 0, 0),
    ("dim7", 4, 0, 3, 0, 0, 0), ("m7b5", 4, 0, 2, 0, 0, 0), ("m7", 1, 0, 2, 0, 0, 0),
    ("7", 0, 0, 2, 0, 0, 0), ("maj7", 0, 0, 1, 0, 0, 0), ("min", 1, 7, 0, 0, 0, 0),
    ("min", 1, 3, 0, 0, 0, 0), ("maj", 0, 7, 0, 0, 0, 0), ("maj", 0, 4, 0, 0, 0, 0),
    ("dim", 4, 0, 0, 0, 0, 0), ("aug", 5, 0, 0, 0, 0, 0), ("min", 1, 0, 0, 0, 0, 0),
    ("maj", 0, 0, 0, 0, 0, 0),
)  # fmt: skip
SIZE = 1 + 12 * len(VOCABULARY)  # ilk sütun "akor yok"

# ``(1, çerçeve, 252)`` girdiyi altı olasılık dizisine çeviren işlev
Network = Callable[[np.ndarray], list[np.ndarray]]


def chord_posterior(
    audio: np.ndarray,
    sample_rate: int,
    notify: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    threads: Callable[[], int] | None = None,
    progress: Callable[[], None] | None = None,
) -> np.ndarray:
    """``(çerçeve, SIZE)``: akorların log olasılığı; çerçeve ``FRAME_SECONDS`` sürer.

    Sütunlar: akor yok, sonra ``VOCABULARY`` sırasıyla her türün 12 kökü (Do'dan başlayarak).
    Model yoksa bir kez indirilir; ``ModelUnavailable``: inemedi ya da çalıştırılamıyor.
    ``notify`` indirme iletisiyle, ``progress`` ağ her parçaya başlarken çağrılır.
    """
    network = _load(notify, cancel, (threads or default_threads)())
    spectrum = _spectrum(mono(audio, sample_rate, RATE))
    size = -(-len(spectrum) // -(-len(spectrum) // _WINDOW))
    parts = []
    for start in range(0, len(spectrum), size):
        if cancel is not None and cancel.is_set():
            raise JobCancelled("İş iptal edildi")
        if progress is not None:
            progress()
        first = max(0, start - _MARGIN)
        try:
            out = network(spectrum[None, first : start + size + _MARGIN])
        except Exception as exc:
            raise ModelUnavailable(f"Akor modeli çalıştırılamadı ({type(exc).__name__}).") from exc
        parts.append(_combine(out)[start - first :][:size])
    return np.concatenate(parts)


def _spectrum(signal: np.ndarray) -> np.ndarray:
    spectrum = librosa_module().hybrid_cqt(
        signal, sr=RATE, hop_length=HOP, fmin=_LOWEST_HZ, n_bins=288, bins_per_octave=36,
        tuning=None,  # akort kaymasını librosa ölçer
    )  # fmt: skip
    return np.abs(spectrum).T[:, _BINS].astype(np.float32)


def _heads() -> np.ndarray:
    """``(SIZE, 6)``: her akorun altı çıkıştaki sınıfı; -1 o çıkışa bakılmaz demektir."""
    rows = [[0, 0, -1, -1, -1, -1]]
    for _, triad, bass, *colours in VOCABULARY:
        rows += [[1 + 12 * triad + r, 1 + (bass + r) % 12, *colours] for r in range(12)]
    return np.array(rows)


_HEADS = _heads()


def _combine(outputs: list[np.ndarray]) -> np.ndarray:
    """Altı çıkışın olasılıklarından akorların log olasılığı."""
    total = np.zeros((len(outputs[0]), SIZE))
    for head, output in enumerate(outputs):
        used = _HEADS[:, head] >= 0
        total[:, used] += np.log(np.maximum(output, 1e-12))[:, _HEADS[used, head]]
    total -= total.max(axis=1, keepdims=True)
    return total - np.log(np.exp(total).sum(axis=1, keepdims=True))


def _load(notify, cancel, threads: int) -> Network:
    if os.environ.get("STEMLAB_BACKEND") == "fake":
        from .standin import chord_heads

        return chord_heads
    if importlib.util.find_spec("onnxruntime") is None:
        raise ModelUnavailable("Akor modeli için gereken 'onnxruntime' kitaplığı bu kurulumda yok.")
    import requests

    try:
        path = fetch(CHORD_MODEL, paths.models_dir(), notify, cancel)
    except (requests.RequestException, RuntimeError, OSError) as exc:
        raise ModelUnavailable(
            "Akor modeli indirilemedi; ilk kullanımda bir kez internet bağlantısı ve 10 MB disk "
            "yeri gerekir."
        ) from exc
    try:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        raise ModelUnavailable(
            f"Akor modeli yüklenemedi; {path} dosyasını silip yeniden deneyin."
        ) from exc
    return lambda spectrum: session.run(None, {"cqt": spectrum})
