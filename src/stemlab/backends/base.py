"""Arka uç arayüzü ve bütün arka uçların kullandığı örtüşmeli parça döngüsü.

Döngü kütüphanenin kendi döngüsü yerine burada tutulur; böylece ilerleme ve iptal
parça düzeyinde çalışır, çıktıya normalizasyon uygulanmaz ve uzun dosyalarda ara
sonuçlar bellekte değil diskte (memmap) birikir.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from ..scratch import scratch_array
from ..types import JobCancelled

MODEL_SAMPLE_RATE = 44100

FractionCallback = Callable[[float], None]
MessageCallback = Callable[[str], None]


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise JobCancelled("İş iptal edildi")


class Backend(Protocol):
    name: str

    def resolve_device(self, requested: str) -> str:
        """İstenen aygıta ("auto", "cpu", "cuda", "mps") karşılık kullanılacak aygıt."""
        ...

    def device_name(self, device: str) -> str: ...

    def run(
        self,
        model: str,
        mix: np.ndarray,
        workdir: Path,
        *,
        device: str,
        overlap: int | None = None,
        progress: FractionCallback | None = None,
        notify: MessageCallback | None = None,
        cancel: threading.Event | None = None,
        on_invalid: MessageCallback | None = None,
    ) -> dict[str, np.ndarray]:
        """``mix`` (2, n; 44,1 kHz; float32) üzerinde modeli çalıştırır.

        Dönen her dizi (2, n) boyutunda, girişle aynı kazançtadır. Anahtarlar
        stemlab kanal adlarıdır. Model bir parçada NaN ya da sonsuz üretirse o parça
        kanalda sıfırlanır ve ``on_invalid`` kanal adıyla çağrılır.
        """
        ...

    def release(self) -> None:
        """Bellekteki modeli bırakır."""
        ...


def chunk_starts(length: int, chunk: int, step: int) -> list[int]:
    """Girişin tamamını kapsayan parça başlangıçları; son parça sona yaslanır."""
    if length <= chunk:
        return [0]
    starts = list(range(0, length - chunk, step))
    starts.append(length - chunk)
    return starts


def run_chunked(
    mix: np.ndarray,
    stems: list[str],
    infer: Callable[[np.ndarray], np.ndarray],
    workdir: Path,
    *,
    chunk: int,
    overlap: int,
    min_chunk: int | None = None,
    pad_multiple: int = 1,
    progress: FractionCallback | None = None,
    cancel: threading.Event | None = None,
    on_invalid: MessageCallback | None = None,
    pad_value: float = 0.0,
) -> dict[str, np.ndarray]:
    """``infer`` işlevini Hann pencereli, örtüşen parçalara uygular.

    ``infer``: (2, m) → (len(stems), 2, m). Parçadan kısa girişler ``min_chunk`` ve
    ``pad_multiple`` değerlerine göre ``pad_value`` ile uzatılır, sonra geri kırpılır.
    """
    length = mix.shape[1]
    chunk = max(chunk, 1)
    if length < chunk:
        padded = max(length, min_chunk if min_chunk is not None else chunk)
        padded = -(-padded // pad_multiple) * pad_multiple
        chunk = min(padded, chunk)
    step = max(chunk // max(overlap, 1), 1)

    # Uçlarda sıfıra inmeyen Hann: baştaki ve sondaki örnekler tek parçayla kapsanır,
    # toplam ağırlığa bölününce yine tam olarak geri elde edilir.
    window = (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(chunk) + 0.5) / chunk) + 1e-4).astype(
        np.float32
    )
    acc = scratch_array(workdir, (len(stems), 2, length))
    weight = np.zeros(length, dtype=np.float32)

    starts = chunk_starts(length, chunk, step)
    for index, start in enumerate(starts):
        check_cancel(cancel)
        part = np.array(mix[:, start : start + chunk], dtype=np.float32)
        valid = part.shape[1]
        if valid < chunk:
            part = np.pad(part, ((0, 0), (0, chunk - valid)), constant_values=pad_value)
        estimate = infer(part)
        if not np.isfinite(estimate).all():
            estimate = np.array(estimate)
            for name, stem in zip(stems, estimate, strict=False):
                if not np.isfinite(stem).all():
                    stem[...] = 0.0
                    if on_invalid:
                        on_invalid(name)
        # Bazı modellerin ISTFT çıktısı birkaç örnek kısa olabilir.
        usable = min(valid, estimate.shape[-1])
        acc[..., start : start + usable] += estimate[..., :usable] * window[:usable]
        weight[start : start + usable] += window[:usable]
        if progress:
            progress((index + 1) / len(starts))
    check_cancel(cancel)

    np.maximum(weight, 1e-8, out=weight)
    for start in range(0, length, 1 << 20):
        acc[..., start : start + (1 << 20)] /= weight[start : start + (1 << 20)]
    return {name: acc[index] for index, name in enumerate(stems)}
