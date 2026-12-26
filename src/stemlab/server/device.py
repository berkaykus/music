"""Aygıt bilgisi: torch'un yüklenmesi saniyeler sürdüğü için arka planda belirlenir."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

from stemlab.types import Engine

log = logging.getLogger("stemlab.server")


@dataclass(frozen=True)
class DeviceState:
    device: str
    name: str
    backend: str
    ready: bool  # belirleme bitti mi (başarısız olsa da)


class DeviceProbe:
    """``state`` hiçbir zaman beklemez ve hata fırlatmaz."""

    def __init__(self, engine: Engine, on_ready: Callable[[], None]) -> None:
        self._engine = engine
        self._on_ready = on_ready
        self.state = DeviceState("cpu", "Aygıt belirleniyor…", "", ready=False)

    def start(self) -> None:
        threading.Thread(target=self._run, name="stemlab-device", daemon=True).start()

    def _run(self) -> None:
        try:
            info = self._engine.device_info()
            state = DeviceState(
                info.get("device", "cpu"), info.get("name", ""), info.get("backend", ""), True
            )
        except BaseException:  # ör. bozuk NVIDIA paketi yüzünden torch yüklenemiyor
            log.exception("Aygıt bilgisi alınamadı")
            state = DeviceState("cpu", "Aygıt belirlenemedi (PyTorch yüklenemedi)", "", True)
        self._on_ready()
        self.state = state
