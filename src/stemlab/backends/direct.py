"""``audio-separator`` listesinde bulunmayan modeller: dosyaları indirir, ağı kurar.

Dosyalar öbür modellerle aynı klasöre yazılır. Adres, boyut ve SHA-256 değeri
``models.MODELS`` içinde sabittir; değeri tutmayan dosya kullanılmaz.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any

from ..models import ModelFile, ModelSpec
from .base import MessageCallback, check_cancel

_BLOCK = 1 << 20
_HEAD = "mask_estimators.0."


class _Rejected(RuntimeError):
    """İndirilen dosya beklenen boyutta ya da içerikte değil."""


def fetch(
    file: ModelFile,
    directory: Path,
    notify: MessageCallback | None = None,
    cancel: threading.Event | None = None,
) -> Path:
    """Dosya yoksa indirir. Yarım kalan indirme ``<ad>.partial`` dosyasından sürer."""
    target = directory / file.name
    if target.is_file() and target.stat().st_size == file.size:
        return target
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / f"{file.name}.partial"
    for attempt in range(2):
        try:
            _download(file, partial, notify, cancel)
            break
        except _Rejected:
            partial.unlink(missing_ok=True)
            if attempt:
                raise
    os.replace(partial, target)
    return target


def _download(
    file: ModelFile,
    partial: Path,
    notify: MessageCallback | None,
    cancel: threading.Event | None,
) -> None:
    import requests

    digest = hashlib.sha256()
    done = 0
    if partial.is_file() and partial.stat().st_size <= file.size:
        with partial.open("rb") as handle:
            while block := handle.read(_BLOCK):
                check_cancel(cancel)
                digest.update(block)
                done += len(block)
    if done < file.size:
        headers = {"Range": f"bytes={done}-"} if done else {}
        with requests.get(file.url, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            if done and response.status_code != 206:  # sunucu kaldığı yerden sürdüremiyor
                digest, done = hashlib.sha256(), 0
            last = -1
            with partial.open("ab" if done else "wb") as handle:
                for block in response.iter_content(_BLOCK):
                    check_cancel(cancel)
                    handle.write(block)
                    digest.update(block)
                    done += len(block)
                    percent = int(20 * done / file.size) * 5
                    if notify and percent != last:
                        last = percent
                        notify(f"Model indiriliyor (%{percent}, {file.size / 1e6:.0f} MB)…")
    if done < file.size:
        # Bağlantı erken kapandı; indirilen bölüm bir sonraki deneme için saklanır.
        raise requests.ConnectionError(f"{file.name}: indirme yarıda kesildi")
    if done != file.size or digest.hexdigest() != file.sha256:
        raise _Rejected(
            f"İndirilen model dosyası beklenenle aynı değil: {file.name}. Yeniden deneyin."
        )


def build(spec: ModelSpec, paths: list[Path], device: str) -> Any:
    """Ağı kurar ve ağırlıkları yükler."""
    network = _roformer(spec, paths) if spec.kind == "bs_roformer" else _mdx23c(spec, paths, device)
    return network.to(device).eval()


def _read(path: Path) -> dict[str, Any]:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _roformer(spec: ModelSpec, paths: list[Path]) -> Any:
    """BS-Roformer. Birden çok dosya varsa gövde ortak, her dosyanın çıkış katmanı ayrıdır.

    Gövde parça başına bir kez hesaplanır; kanal başına yalnızca küçük çıkış katmanı eklenir.
    """
    import torch
    from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

    network = BSRoformer(num_stems=len(paths), **spec.network)
    state: dict[str, Any] = {}
    for index, path in enumerate(paths):
        for name, value in _read(path).items():
            if name.startswith(_HEAD):
                state[f"mask_estimators.{index}.{name.removeprefix(_HEAD)}"] = value
            elif index == 0:
                state[name] = value
            elif name not in state or not torch.equal(state[name], value):
                raise RuntimeError(f"Model dosyalarının ortak bölümü uyuşmuyor: {path.name}")
    network.load_state_dict(state)
    return network


def _mdx23c(spec: ModelSpec, paths: list[Path], device: str) -> Any:
    from audio_separator.separator.uvr_lib_v5.tfc_tdf_v3 import TFC_TDF_net
    from ml_collections import ConfigDict

    network = TFC_TDF_net(ConfigDict(spec.network), device=device)
    network.load_state_dict(_read(paths[0]))
    return network
