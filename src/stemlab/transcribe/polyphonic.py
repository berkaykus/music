"""Çok sesli kanalların (gitar, piyano) notaları: sinir ağı ve çıkışının notaya çevrilmesi.

Ağ sesi 10 saniyelik pencerelerle okur; pencerelerin 1 saniyelik kenarları kullanılmaz.
``STEMLAB_BACKEND=fake`` iken ağın yerini ``standin.py`` alır, model indirilmez.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from .. import paths
from ..backends.direct import fetch
from ..models import NOTE_MODELS
from ..types import JobCancelled
from .signal import HOP_SECONDS, is_silent, level_db, mono
from .types import Note

RATE = 16000
_WINDOW = 10 * RATE
_MARGIN = RATE
_STEP = _WINDOW - 2 * _MARGIN
_LEAD = 0.1  # başa eklenen sessizlik (saniye): kaydın ilk anındaki notanın da tepesi tam çıksın
_LOWEST = 21  # ağın ilk sütunu: La0
_LONGEST = 600  # çerçeve
_SHORTEST = 0.03  # saniye
_OFFSET_THRESHOLD = 0.3
_FRAME_THRESHOLD = 0.25
_RETUNE_CENTS = 15.0  # bundan küçük akort kayması ağın sonucunu değiştirmiyor

LOW_E = 40
_LOW_D = 38
HIGHEST_FRET = 22
_TOP = 64 + HIGHEST_FRET
_DROP_SHARE = 0.015

# (başlangıç, bitiş, sürme, vuruş gücü); her biri (çerçeve, 88)
Activations = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
ProgressCallback = Callable[[float], None]


class ModelUnavailable(RuntimeError):
    """Nota modeli indirilemedi ya da çalıştırılamıyor; diğer kanalların notaları yazılabilir."""


@dataclass(frozen=True)
class _Instrument:
    label: str
    threshold: float  # nota başlangıcı sayılmak için en az olasılık
    strict: float  # "daha az nota" seçilince


_INSTRUMENTS = {
    "gitar": _Instrument("Gitar", 0.35, 0.5),
    "piyano": _Instrument("Piyano", 0.4, 0.55),
}


def transcribe_guitar(
    audio: np.ndarray,
    sample_rate: int,
    tuning_cents: float = 0.0,
    fewer_notes: bool = False,
    progress: ProgressCallback | None = None,
    notify: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    threads: Callable[[], int] | None = None,
) -> list[Note]:
    """Gitar notaları: akorlar dahil, kayıttaki zamanlarıyla.

    Gitarın ses alanı dışındaki notalar atılır; Re2 ancak yinelenerek çalınıyorsa (Re'ye
    indirilmiş 6. tel) kalır. ``fewer_notes``: kuşkulu notaları yazma. ``progress`` 0..1
    değeriyle, ``notify`` indirme iletisiyle çağrılır; ikisinin fırlattığı hata işi durdurur.
    """
    found = _transcribe(
        "gitar", audio, sample_rate, tuning_cents, fewer_notes, progress, notify, cancel, threads
    )
    signal = mono(audio, sample_rate, RATE)
    notes = _playable_range(found)
    return _with_loudness(notes, signal)


def transcribe_piano(
    audio: np.ndarray,
    sample_rate: int,
    tuning_cents: float = 0.0,
    fewer_notes: bool = False,
    progress: ProgressCallback | None = None,
    notify: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    threads: Callable[[], int] | None = None,
) -> list[Note]:
    """Piyano notaları; parametreler ``transcribe_guitar`` ile aynıdır."""
    return _transcribe(
        "piyano", audio, sample_rate, tuning_cents, fewer_notes, progress, notify, cancel, threads
    )


def _transcribe(
    name: str, audio, sample_rate, tuning_cents, fewer_notes, progress, notify, cancel, threads
) -> list[Note]:
    if is_silent(audio):
        return []
    # Akortsuz kayıt La=440'a getirilir: örnekleme hızı farklıymış gibi okunur, zamanlar düzeltilir.
    stretch = 2 ** (tuning_cents / 1200) if abs(tuning_cents) > _RETUNE_CENTS else 1.0
    signal = mono(audio, sample_rate / stretch if stretch != 1 else sample_rate, RATE)
    signal = np.pad(signal, (round(_LEAD * RATE), 0))
    model = _load(name, notify, cancel)
    parts = list(_windows(model, signal, progress or (lambda fraction: None), cancel, threads))
    activations = tuple(np.concatenate(part) for part in zip(*parts, strict=True))
    kind = _INSTRUMENTS[name]
    notes = decode(activations, kind.strict if fewer_notes else kind.threshold)
    notes = [
        replace(n, start=max(0.0, n.start - _LEAD) / stretch, duration=n.duration / stretch)
        for n in notes
    ]
    length = len(audio) / sample_rate
    return [n for n in notes if n.start < length]


# -- ağ -----------------------------------------------------------------------------------

Model = Callable[[np.ndarray], Activations]


def _load(name: str, notify, cancel) -> Model:
    """10 saniyelik pencereyi çıkışlara çeviren işlev; ağırlıklar yoksa indirilir."""
    if os.environ.get("STEMLAB_BACKEND") == "fake":
        from .standin import activations

        return activations
    label = _INSTRUMENTS[name].label
    if importlib.util.find_spec("torch") is None:
        raise ModelUnavailable(
            f"{label} notaları için gereken 'torch' kitaplığı bu kurulumda yok. "
            "stemlab'i 'cpu' ya da 'gpu' ekiyle yeniden kurun."
        )
    import requests

    file = NOTE_MODELS[name]
    try:
        path = fetch(file, paths.models_dir(), notify, cancel)
    except requests.RequestException as exc:
        raise ModelUnavailable(
            f"{label} nota modeli indirilemedi: {file.name}. Model ilk kullanımda bir kez indirilir "
            "ve bunun için internet bağlantısı gerekir; bağlantıyı denetleyip yeniden deneyin."
        ) from exc
    import torch

    from .crnn import load_network

    try:
        network = load_network(path)
    except Exception as exc:
        raise ModelUnavailable(
            f"{label} nota modeli yüklenemedi: {file.name}. Dosya bozuk olabilir; "
            f"{paths.models_dir()} klasöründen silip yeniden deneyin."
        ) from exc

    def run(window: np.ndarray) -> Activations:
        with torch.inference_mode():
            return tuple(out[0].numpy() for out in network(torch.from_numpy(window)[None]))

    return run


def _windows(
    model: Model, signal: np.ndarray, progress: ProgressCallback, cancel, threads
) -> Iterator[Activations]:
    """Pencerelerin ortadaki 8 saniyesi; art arda eklenince sesin tümünü örter."""
    count = -(-len(signal) // _STEP)
    # İlk pencerenin atılan kenarı, başa eklenen 1 saniyelik sessizliktir.
    padded = np.pad(signal, (_MARGIN, count * _STEP + _MARGIN - len(signal)))
    first, last = _MARGIN * 100 // RATE, (_MARGIN + _STEP) * 100 // RATE
    choose = threads or default_threads
    for index in range(count):
        if cancel is not None and cancel.is_set():
            raise JobCancelled("İş iptal edildi")
        progress(index / count)
        with _limited_threads(choose()):
            out = model(padded[index * _STEP : index * _STEP + _WINDOW])
        yield tuple(part[first:last] for part in out)
    progress(1.0)


def default_threads() -> int:
    """Çekirdeklerin yarısı, en çok dört.

    Daha fazlası, başka bir program da çalışırken ters teper: ağın iş parçacıkları birbirini
    bekler. 4 çekirdekte, bir çekirdek başka işle doluyken 3 iş parçacığı 2'den 4 kat yavaştı.
    """
    return max(1, min(4, (os.cpu_count() or 2) // 2))


@contextlib.contextmanager
def _limited_threads(count: int) -> Iterator[None]:
    """torch'u bu iş parçacığında ``count`` çekirdekle çalıştırır.

    torch, son verilen sayıyı sonradan açılan iş parçacıklarının başlangıç değeri de yapar.
    Aynı anda başlayan bir ayırma yavaşlamasın diye o değer hemen geri alınır.
    """
    if os.environ.get("STEMLAB_BACKEND") == "fake":
        yield
        return
    import torch

    before = torch.get_num_threads()
    if before == count:
        yield
        return
    torch.set_num_threads(count)
    _elsewhere(lambda: torch.set_num_threads(before))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _elsewhere(action: Callable[[], None]) -> None:
    worker = threading.Thread(target=action, name="stemlab-threads")
    worker.start()
    worker.join()


# -- çıkıştan notaya ------------------------------------------------------------------------


def decode(activations: Activations, threshold: float) -> list[Note]:
    """Başlangıç eğrisindeki her yerel tepe bir notadır.

    Nota; bitiş eğrisindeki tepede, sürme eğrisi eşiğin altına inince ya da aynı perdenin
    yeniden vuruluşunda biter.
    """
    onset, offset, frame, velocity = activations
    starts, start_shift = _peaks(onset, threshold, 2)
    stops, stop_shift = _peaks(offset, _OFFSET_THRESHOLD, 4)
    total = len(onset)
    notes = []
    for key in np.flatnonzero(starts.any(axis=0)):
        begins = np.flatnonzero(starts[:, key])
        for order, begin in enumerate(begins):
            again = begins[order + 1] if order + 1 < len(begins) else None
            limit = min(begin + _LONGEST, total - 1 if again is None else again - 1)
            end, shift = limit, 0.0 if again is not None else stop_shift[limit, key]
            quiet = np.flatnonzero(frame[begin + 1 : limit + 1, key] <= _FRAME_THRESHOLD)
            if len(quiet):
                end = begin + 1 + quiet[0]
                peaks = begin + 1 + np.flatnonzero(stops[begin + 1 : end + 1, key])
                # Bitiş tepesi, notanın son yarısındaysa sürme eğrisinden daha doğrudur.
                if len(peaks) and peaks[0] - begin > end - peaks[0]:
                    end = peaks[0]
                shift = stop_shift[end, key]
            start = (begin + start_shift[begin, key]) * HOP_SECONDS
            duration = max((end + shift) * HOP_SECONDS - start, 0.01)
            if duration < _SHORTEST:
                continue
            notes.append(
                Note(
                    start=max(0.0, float(start)),
                    duration=float(duration),
                    pitch=int(key) + _LOWEST,
                    velocity=int(np.clip(round(float(velocity[begin, key]) * 128), 1, 127)),
                    confidence=round(float(onset[begin, key]), 3),
                )
            )
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def _peaks(curve: np.ndarray, threshold: float, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """``reach`` çerçeve boyunca iki yana inen tepeler ve çerçeve altı yerleri (-0,5..0,5)."""
    count = len(curve)
    found = curve > threshold
    found[:reach] = found[count - reach :] = False
    for step in range(reach):
        inner = slice(reach, count - reach)
        left = curve[reach - step : count - reach - step] >= curve[
            reach - step - 1 : count - reach - step - 1
        ]  # fmt: skip
        right = curve[reach + step : count - reach + step] >= curve[
            reach + step + 1 : count - reach + step + 1
        ]  # fmt: skip
        found[inner] &= left & right
    shift = np.zeros_like(curve)
    at, key = np.nonzero(found)
    before, middle, after = curve[at - 1, key], curve[at, key], curve[at + 1, key]
    slope = np.where(before > after, middle - after, middle - before)
    shift[at, key] = np.where(slope > 1e-9, (after - before) / np.maximum(slope, 1e-9) / 2, 0)
    return found, shift


def _playable_range(notes: list[Note]) -> list[Note]:
    low = [n for n in notes if n.pitch in (_LOW_D, _LOW_D + 1)]
    # Tek tük pes ses bas sızıntısıdır; indirilmiş telde ise parçanın çeşitli yerlerinde yinelenir.
    places = {int(n.start // 10) for n in low}
    dropped = len(low) >= _DROP_SHARE * len(notes) and len(low) >= 4 and len(places) >= 2
    lowest = _LOW_D if dropped else LOW_E
    return [n for n in notes if lowest <= n.pitch <= _TOP]


def _with_loudness(notes: list[Note], signal: np.ndarray) -> list[Note]:
    """Gitar ağının vuruş gücü kullanılamıyor; başlangıçtaki ses düzeyi yazılır."""
    if not notes:
        return []
    level = level_db(signal, RATE)
    at = [min(round(n.start / HOP_SECONDS), len(level) - 1) for n in notes]
    struck = np.array([level[k : k + 8].max() for k in at])
    velocity = np.clip(np.round(100 + 2.2 * (struck - np.percentile(struck, 95))), 20, 127)
    return [replace(n, velocity=int(v)) for n, v in zip(notes, velocity, strict=True)]
