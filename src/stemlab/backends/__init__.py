"""Ayırma arka uçları: gerçek modeller (``audio-separator``) ve test motoru (``fake``)."""

from __future__ import annotations

from .base import Backend


def create_backend(name: str) -> Backend:
    """``STEMLAB_BACKEND`` değerine karşılık gelen arka ucu kurar."""
    if name == "fake":
        from .fake import FakeBackend

        return FakeBackend()
    if name == "audio-separator":
        from .audio_separator_backend import AudioSeparatorBackend

        return AudioSeparatorBackend()
    raise ValueError(
        f"Bilinmeyen STEMLAB_BACKEND değeri: {name!r} (geçerli: 'audio-separator', 'fake')"
    )


__all__ = ["Backend", "create_backend"]
