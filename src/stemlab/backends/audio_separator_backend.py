"""Gerçek modeller: ``audio-separator`` paketi modeli indirir ve kurar, çıkarımı biz sürdürürüz.

Paketin dosya çıktısı kullanılmaz: varsayılan yolda giriş ve çıkış tepe normalizasyonundan
geçer ve ara dosyalar 16 bit'e düşebilir. Burada yalnızca yüklenen PyTorch modeli alınır,
parça döngüsü ``run_chunked`` ile kurulur; çıktı girişle aynı kazançta float32'dir.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import platform
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .. import paths
from ..gpu_pack import _pid_alive
from ..models import MODELS, ModelSpec
from . import direct
from .base import FractionCallback, MessageCallback, check_cancel, run_chunked

log = logging.getLogger(__name__)

# Modellerin çıkış adı → stemlab kanal adı.
_STEM_ALIASES = {"hh": "hihat", "drum": "drums", "tom": "toms", "keys": "piano"}


@contextlib.contextmanager
def _download_hook(
    notify: MessageCallback | None, cancel: threading.Event | None
) -> Iterator[None]:
    """Model indirilirken yüzdeyi bildirir ve iptali dinler.

    Paket indirme ilerlemesini modül düzeyindeki ``tqdm`` ile gösterir; süre boyunca
    onun yerine kendi sayacımız geçer.
    """
    from audio_separator.separator import separator as module

    class _Counter:
        def __init__(self, *args: Any, total: int = 0, **kwargs: Any) -> None:
            self.total, self.done, self.last = total, 0, -1

        def update(self, amount: int = 1) -> None:
            check_cancel(cancel)
            self.done += amount
            percent = int(20 * self.done / self.total) * 5 if self.total else 0
            # Küçük yardımcı dosyalar için ileti üretme.
            if notify and percent != self.last and self.total > 5_000_000:
                self.last = percent
                size = self.total / 1e6
                notify(f"Model indiriliyor (%{percent}, {size:.0f} MB)…")

        def close(self) -> None:
            pass

    original = getattr(module, "tqdm", None)
    module.tqdm = _Counter
    try:
        yield
    finally:
        module.tqdm = original


def _offline_message(model: str) -> str:
    return (
        f"Model indirilemedi: {MODELS[model].filename}. Modeller ilk kullanımda bir kez indirilir "
        "ve bunun için internet bağlantısı gerekir; bağlantıyı denetleyip yeniden deneyin."
    )


def _mono_stats(mix: np.ndarray, block: int = 1 << 20) -> tuple[float, float]:
    """Kanalların ortalamasının ortalama ve standart sapması; dizi belleğe tümüyle alınmaz."""
    length = mix.shape[1]
    if not length:
        return 0.0, 1e-8

    def mono(start: int) -> np.ndarray:
        return np.asarray(mix[:, start : start + block]).mean(axis=0, dtype=np.float64)

    starts = range(0, length, block)
    mean = sum(float(mono(s).sum()) for s in starts) / length
    variance = sum(float(np.square(mono(s) - mean).sum()) for s in starts) / length
    return mean, max(variance**0.5, 1e-8)


def _remove_stale_downloads(directory: Path) -> None:
    """Yarıda kesilmiş süreçlerden kalan ``<model>.<süreç no>.partial`` dosyalarını siler."""
    for path in directory.glob("*.partial"):
        owner = path.name.removesuffix(".partial").rpartition(".")[2]
        if owner.isdigit() and not _pid_alive(int(owner)):
            with contextlib.suppress(OSError):  # başka biri silmiş ya da hâlâ açık olabilir
                path.unlink()


class AudioSeparatorBackend:
    name = "audio-separator"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._separator: Any = None
        self._loaded: tuple[str, str] | None = None
        self._direct: Any = None  # listede olmayan modelin ağı

    # -- aygıt ---------------------------------------------------------------

    def resolve_device(self, requested: str) -> str:
        import torch

        available = ["cpu"]
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            available.insert(0, "mps")
        if torch.cuda.is_available():
            available.insert(0, "cuda")
        if requested in ("auto", "", None):
            return available[0]
        if requested not in available:
            raise ValueError(
                f"İstenen aygıt kullanılamıyor: {requested} "
                f"(kullanılabilir: {', '.join(available)})"
            )
        return requested

    def device_name(self, device: str) -> str:
        if device == "cuda":
            import torch

            return torch.cuda.get_device_name(0)
        if device == "mps":
            return "Apple GPU (Metal)"
        with contextlib.suppress(OSError):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return platform.processor() or platform.machine() or "CPU"

    # -- model yükleme ---------------------------------------------------------

    def _get_separator(self) -> Any:
        if self._separator is None:
            paths.ensure_tools_on_path()
            from audio_separator.separator import Separator

            directory = paths.models_dir()
            directory.mkdir(parents=True, exist_ok=True)
            self._separator = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(directory),
                output_dir=tempfile.gettempdir(),  # kullanılmaz; dosya yazdırmıyoruz
            )
            self._separator.model_file_dir = str(directory)
        return self._separator

    def _load(
        self,
        model: str,
        device: str,
        notify: MessageCallback | None,
        cancel: threading.Event | None,
    ) -> Any:
        import requests
        import torch

        separator = self._get_separator()
        if self._loaded == (model, device) and separator.model_instance is not None:
            return separator.model_instance
        # Yeni modeli yüklemeden önce eskisini bırak; ikisi birden bellekte durmasın.
        self._unload()
        separator.torch_device = torch.device(device)
        with _download_hook(notify, cancel):
            _remove_stale_downloads(paths.models_dir())
            try:
                separator.download_model_files(MODELS[model].filename)
            except (requests.RequestException, RuntimeError) as exc:
                raise RuntimeError(_offline_message(model)) from exc
            check_cancel(cancel)
            if notify:
                notify("Model yükleniyor…")
            try:
                separator.load_model(MODELS[model].filename, force_reload=True)
            except requests.RequestException as exc:
                raise RuntimeError(_offline_message(model)) from exc
            except SystemExit as exc:  # paket bozuk model dosyasında sys.exit çağırıyor
                raise RuntimeError(
                    f"Model yüklenemedi: {MODELS[model].filename}. Dosya bozuk olabilir; "
                    f"{paths.models_dir()} klasöründen silip yeniden deneyin."
                ) from exc
        self._loaded = (model, device)
        return separator.model_instance

    def _load_direct(
        self,
        model: str,
        device: str,
        notify: MessageCallback | None,
        cancel: threading.Event | None,
    ) -> Any:
        import requests

        if self._loaded == (model, device) and self._direct is not None:
            return self._direct
        self._unload()
        spec, directory = MODELS[model], paths.models_dir()
        _remove_stale_downloads(directory)
        try:
            files = [direct.fetch(file, directory, notify, cancel) for file in spec.files]
        except requests.RequestException as exc:
            raise RuntimeError(_offline_message(model)) from exc
        check_cancel(cancel)
        if notify:
            notify("Model yükleniyor…")
        self._direct = direct.build(spec, files, device)
        self._loaded = (model, device)
        return self._direct

    def _unload(self) -> None:
        self._loaded = None
        listed = self._separator is not None and self._separator.model_instance is not None
        if not listed and self._direct is None:
            return
        self._direct = None
        if listed:
            self._separator.model_instance = None
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def release(self) -> None:
        with self._lock:
            self._unload()

    # -- çıkarım ----------------------------------------------------------------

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
        import torch

        with self._lock:
            spec = MODELS[model]
            if spec.files:
                network = self._load_direct(model, device, notify, cancel)
                stems, infer, settings = self._network(network, spec, device)
            else:
                instance = self._load(model, device, notify, cancel)
                if type(instance).__name__ == "DemucsSeparator":
                    stems, infer, settings = self._demucs(instance, mix, device)
                else:
                    stems, infer, settings = self._mdxc(instance, device)
            names = stems
            if not spec.files:
                # Modelin adlarını stemlab adlarına çevir ("Vocals" → ör. "lead_vocals").
                names = [_STEM_ALIASES.get(s.lower(), s.lower()) for s in stems]
                names = [spec.renames.get(s, s) for s in names]
            with torch.inference_mode():
                estimates = run_chunked(
                    mix, names, infer, workdir,
                    overlap=overlap or 2, progress=progress, cancel=cancel,
                    on_invalid=on_invalid, **settings,
                )  # fmt: skip
        return {name: estimates[name] for name in spec.stems}

    @staticmethod
    def _network(
        network: Any, spec: ModelSpec, device: str
    ) -> tuple[list[str], Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """``direct.build`` ile kurulan ağ: (1, 2, n) → (1, [kanal,] 2, n)."""
        import torch

        def infer(part: np.ndarray) -> np.ndarray:
            out = network(torch.from_numpy(part)[None].to(device))[0]
            return (out[None] if out.ndim == 2 else out).float().cpu().numpy()

        settings: dict[str, Any] = {"chunk": spec.chunk}
        if spec.kind == "bs_roformer":
            hop = spec.network["stft_hop_length"]
            settings.update(min_chunk=hop * 300, pad_multiple=hop)
        return list(spec.stems), infer, settings

    @staticmethod
    def _mdxc(
        instance: Any, device: str
    ) -> tuple[list[str], Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """Roformer ve MDX23C ağları: (1, 2, n) → (1, [kanal,] 2, n)."""
        import torch

        config = instance.model_data_cfgdict
        target = config.training.get("target_instrument")
        stems = [target] if target else list(config.training.instruments)
        network = instance.model_run
        roformer = bool(instance.is_roformer)
        hop = int(
            (config.model.get("stft_hop_length") if roformer else None) or config.audio.hop_length
        )
        chunk = hop * (int(config.inference.dim_t) - 1)
        if roformer:
            # Paket parçayı inference.dim_t'den türetir; bazı dosyalarda bu, modelin
            # eğitildiği uzunluktan (audio.chunk_size) kısadır ve bağlamı daraltır.
            native = int(config.audio.get("chunk_size") or chunk)
            chunk = round(native / hop) * hop

        def infer(part: np.ndarray) -> np.ndarray:
            out = network(torch.from_numpy(part)[None].to(device))[0]
            if out.ndim == 2:
                out = out[None]
            return out[: len(stems)].float().cpu().numpy()

        settings: dict[str, Any] = {"chunk": chunk}
        if roformer:
            # Roformer değişken uzunluk kabul eder; kısa dosyada bütün parçayı hesaplama.
            settings.update(min_chunk=hop * 300, pad_multiple=hop)
        return stems, infer, settings

    @staticmethod
    def _demucs(
        instance: Any, mix: np.ndarray, device: str
    ) -> tuple[list[str], Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
        """Demucs v4: giriş tüm parçanın ortalaması/sapması ile ölçeklenir, çıkışta geri alınır."""
        import torch

        instance._ensure_model_loaded()
        bag = instance.demucs_model_instance
        members = list(getattr(bag, "models", [bag]))
        weights = np.asarray(getattr(bag, "weights", [[1.0] * len(bag.sources)]), dtype=np.float32)
        weights = weights / weights.sum(axis=0, keepdims=True)
        chunk = min(int(float(m.segment) * m.samplerate) for m in members)

        mean, std = _mono_stats(mix)

        def infer(part: np.ndarray) -> np.ndarray:
            x = ((torch.from_numpy(part) - mean) / std)[None].to(device)
            total: np.ndarray | None = None
            for member, member_weights in zip(members, weights, strict=True):
                if not member_weights.any():
                    continue
                out = member.to(device)(x)[0].float().cpu().numpy() * member_weights[:, None, None]
                total = out if total is None else total + out
            assert total is not None
            return total * std

        # Kısa parça ortalama değerle uzatılır: ölçeklemeden sonra sessizliğe karşılık gelir.
        return list(bag.sources), infer, {"chunk": chunk, "pad_value": mean}
