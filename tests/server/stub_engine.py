"""Sunucu testleri için ``Engine`` arayüzünü uygulayan küçük motor."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from stemlab.types import (
    DRUM_SUBSTEMS,
    MAIN_STEMS,
    SUBSTEM_PARENTS,
    VOCAL_SUBSTEMS,
    AudioInfo,
    ExportOptions,
    JobCancelled,
    PresetInfo,
    ProgressEvent,
    SeparationOptions,
    SeparationResult,
    StemFile,
)


def preset(id: str, label: str, models: tuple[str, ...], split: bool, speed: float) -> PresetInfo:
    return PresetInfo(
        id=id,
        label=label,
        description="Açıklama.",
        stems=MAIN_STEMS,
        models=models,
        supports_drum_split=split,
        supports_vocal_split=split,
        supports_other_split=split,
        relative_speed=speed,
    )


class StubEngine:
    def __init__(self) -> None:
        self.steps = 3
        self.step_seconds = 0.01
        self.gate: threading.Event | None = None  # verilirse ayırma burada bekler
        self.cancel_hold: threading.Event | None = None  # iptalden sonra bırakmayı geciktirir
        self.fail: BaseException | None = None
        self.export_error: BaseException | None = None
        self.export_gate: threading.Event | None = None
        self.export_started = threading.Event()
        self.device_gate: threading.Event | None = None
        self.device_error: BaseException | None = None
        self.after_probe = None  # yüklenen dosyanın yoluyla çağrılır
        self.peak_calls: list[tuple[str, int]] = []
        self.calls: list[str] = []
        self.last_options: SeparationOptions | None = None
        self.empty: set[str] = set()  # şarkıda bulunmayan ana kanallar
        self.extra: dict[str, str] = {}  # motorun ileride üretebileceği yeni adlar → üst kanal
        self.active = 0
        self.max_active = 0
        self.threads: set[str] = set()
        self.last_export: tuple[list[StemFile], ExportOptions] | None = None

    def probe(self, path: Path) -> AudioInfo:
        info = sf.info(str(path))  # ses değilse hata fırlatır
        if self.after_probe is not None:
            self.after_probe(path)
        return AudioInfo(info.duration, info.samplerate, info.channels, "pcm_s16le", 16)

    def list_presets(self) -> list[PresetInfo]:
        return [
            preset("fast", "Hızlı", ("a",), False, 0.5),
            preset("balanced", "Dengeli", ("a",), True, 3.0),
            preset("studio", "Stüdyo", ("a", "b"), True, 6.0),
        ]

    def device_info(self) -> dict[str, str]:
        if self.device_gate is not None:
            self.device_gate.wait(60)
        if self.device_error is not None:
            raise self.device_error
        return {"device": "cpu", "name": "Stub CPU", "backend": "stub"}

    def _pause(self, seconds: float, cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.wait(seconds):
            if self.cancel_hold is not None:
                self.cancel_hold.wait(30)
            raise JobCancelled

    def separate(
        self,
        input_path: Path,
        out_dir: Path,
        options: SeparationOptions,
        progress=None,
        cancel: threading.Event | None = None,
    ) -> SeparationResult:
        self.last_options = options
        self.threads.add(threading.current_thread().name)
        self.calls.append(input_path.parent.name)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            for i in range(self.steps):
                progress(ProgressEvent(i / self.steps, "separate", f"Adım {i + 1}"))
                self._pause(self.step_seconds, cancel)
            while self.gate is not None and not self.gate.is_set():
                self._pause(0.01, cancel)
            if self.fail is not None:
                raise self.fail
            source = sf.info(str(input_path))
            info = AudioInfo(source.duration, source.samplerate, source.channels, "pcm_s16le", 16)
            subs: list[str] = []
            for parent, wanted, parts in (
                ("drums", options.split_drums, DRUM_SUBSTEMS),
                ("vocals", options.split_vocals, VOCAL_SUBSTEMS),
                # "wind" kendi içinde de bölünür: iki düzeyli örnek
                ("other", options.split_other, ("wind", "keys", "other_rest", "sax", "wind_rest")),
            ):
                if parent not in self.empty if options.auto_split else wanted:
                    progress(ProgressEvent(0.9, f"split_{parent}", f"{parent} bölünüyor"))
                    subs += parts
            names = [(n, None) for n in MAIN_STEMS]
            names += [(n, SUBSTEM_PARENTS[n]) for n in subs]
            names += self.extra.items()
            frames = source.frames
            t = np.arange(frames) / info.sample_rate
            stems = []
            for i, (name, parent) in enumerate(names):
                silent = name in self.empty
                level = 0.0 if silent else 0.1
                tone = (level * np.sin(2 * np.pi * 110 * (i + 1) * t)).astype("float32")
                path = out_dir / f"{name}.wav"
                data = np.repeat(tone[:, None], info.channels, axis=1)
                sf.write(path, data, info.sample_rate, subtype="FLOAT")
                stems.append(StemFile(name, path, parent, level, -23.0, silent))
            progress(ProgressEvent(1.0, "finalize", "Bitiyor"))
            return SeparationResult(
                info, stems, options.preset, ["stub"], "cpu", 0.1, float("-inf"), []
            )
        finally:
            self.active -= 1

    def export(self, stems: list[StemFile], out_dir: Path, options: ExportOptions) -> list[Path]:
        self.last_export = (stems, options)
        self.export_started.set()
        if self.export_gate is not None:
            self.export_gate.wait(30)
        if self.export_error is not None:
            (out_dir / "yarim.wav").write_bytes(b"x")
            raise self.export_error
        data = {s.name: sf.read(s.path, dtype="float32", always_2d=True) for s in stems}
        rate = next(iter(data.values()))[1]
        ext = options.format

        def write(name: str, samples: np.ndarray) -> Path:
            path = out_dir / f"{name}.{ext}"
            if ext in ("wav", "flac"):
                sf.write(path, samples, rate, subtype="PCM_24")
            else:
                path.write_bytes(b"sahte ses")
            return path

        base = options.base_name
        if options.layout == "separate":
            return [write(f"{base} - {n}", d) for n, (d, _) in data.items()]
        if options.layout == "multichannel":
            return [write(f"{base} - multi", np.hstack([d for d, _ in data.values()]))]
        return [write(f"{base} - mix", sum(d for d, _ in data.values()))]

    def peaks(self, path: Path, points: int) -> list[float]:
        self.peak_calls.append((path.name, points))
        data, _ = sf.read(path, dtype="float32", always_2d=True)
        blocks = np.array_split(np.abs(data).max(axis=1), points)
        return [float(b.max()) if len(b) else 0.0 for b in blocks]
