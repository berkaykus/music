"""``types.Engine`` arayüzünün gerçeklemesi ve ``get_engine``."""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path

from . import audio, export, pipeline
from .backends import Backend, create_backend
from .presets import PRESETS
from .types import (
    AudioInfo,
    Engine,
    ExportOptions,
    PresetInfo,
    ProgressCallback,
    SeparationOptions,
    SeparationResult,
    StemFile,
)


class StemEngine:
    def __init__(self, backend: Backend) -> None:
        self._backend = backend

    def probe(self, path: Path) -> AudioInfo:
        return audio.probe(Path(path))

    def list_presets(self) -> list[PresetInfo]:
        return [preset.info() for preset in PRESETS.values()]

    def device_info(self) -> dict[str, str]:
        device = self._backend.resolve_device("auto")
        return {
            "device": device,
            "name": self._backend.device_name(device),
            "backend": self._backend.name,
        }

    def separate(
        self,
        input_path: Path,
        out_dir: Path,
        options: SeparationOptions,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> SeparationResult:
        try:
            return pipeline.separate(
                self._backend, Path(input_path), Path(out_dir), options, progress, cancel
            )
        finally:
            self._backend.release()

    def export(self, stems: list[StemFile], out_dir: Path, options: ExportOptions) -> list[Path]:
        return self.export_with_warnings(stems, out_dir, options)[0]

    def export_with_warnings(
        self, stems: list[StemFile], out_dir: Path, options: ExportOptions
    ) -> tuple[list[Path], list[str]]:
        """``export`` ile aynı; kırpma/kısma uyarılarını da döndürür (Türkçe)."""
        return export.export(stems, Path(out_dir), options)

    def peaks(self, path: Path, points: int) -> list[float]:
        return audio.peaks(Path(path), points)


@functools.lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Süreç boyunca tek motor. Arka uç ``STEMLAB_BACKEND`` ile seçilir."""
    return StemEngine(create_backend(os.environ.get("STEMLAB_BACKEND") or "audio-separator"))
