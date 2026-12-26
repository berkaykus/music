"""Ön ayarların ayırma kalitesini gerçek kanallarla ölçer (SDR, dB).

Veri kümesi düzeni: ``<klasör>/<parça>/<kanal>.wav``; kanal adları stemlab adlarıdır
(vocals, drums, bass, guitar, piano, other; isteğe bağlı kick, lead_vocals, …).
Miks, ana kanalların toplamından üretilir. Eksik kanal "parçada yok" sayılır.

    python scripts/benchmark.py veri/ --presets fast balanced studio
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from stemlab.engine import get_engine
from stemlab.pipeline import stem_names
from stemlab.types import MAIN_STEMS, SeparationOptions


def read(path: Path) -> np.ndarray:
    return sf.read(path, dtype="float64", always_2d=True)[0]


def sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Kazanç düzeltmesi yapılmayan, tüm parça üzerinden SDR."""
    error = np.square(reference - estimate).sum()
    return float(10 * np.log10(np.square(reference).sum() / max(error, 1e-20)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--presets", nargs="+", default=["fast", "balanced", "studio"])
    parser.add_argument("--clips", nargs="+", help="yalnızca bu parçalar")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-drums", action="store_true")
    parser.add_argument("--split-vocals", action="store_true")
    parser.add_argument("--split-other", action="store_true")
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    def options_for(preset: str) -> SeparationOptions:
        return SeparationOptions(
            preset,
            args.split_drums,
            args.split_vocals,
            args.device,
            split_other=args.split_other,
            auto_split=args.auto,
        )

    names = stem_names(options_for(args.presets[0]))
    clips = [c for c in sorted(args.dataset.iterdir()) if c.is_dir()]
    if args.clips:
        clips = [c for c in clips if c.name in args.clips]

    print("ön ayar    parça            " + " ".join(f"{n[:7]:>7}" for n in names) + "   süre/ses")
    for preset in args.presets:
        scores: dict[str, list[float]] = {name: [] for name in names}
        speeds = []
        for clip in clips:
            references = {n: read(clip / f"{n}.wav") for n in names if (clip / f"{n}.wav").exists()}
            mix = sum(references[n] for n in MAIN_STEMS if n in references)
            rate = sf.info(next(clip.glob("*.wav"))).samplerate
            with tempfile.TemporaryDirectory() as tmp:
                sf.write(f"{tmp}/mix.wav", mix.astype(np.float32), rate, subtype="FLOAT")
                started = time.monotonic()
                get_engine().separate(Path(tmp, "mix.wav"), Path(tmp, "out"), options_for(preset))
                speeds.append((time.monotonic() - started) / (len(mix) / rate))
                # Üretilmeyen alt kanal, enstrümanın bulunamadığı anlamına gelir: sessizlik sayılır.
                files = {n: Path(tmp, "out", f"{n}.wav") for n in references}
                row = {
                    n: sdr(r, read(files[n]) if files[n].exists() else np.zeros_like(r))
                    for n, r in references.items()
                }
            for name, value in row.items():
                scores[name].append(value)
            cells = " ".join(f"{row[n]:7.2f}" if n in row else "      –" for n in names)
            print(f"{preset:10} {clip.name[:16]:16} {cells}   {speeds[-1]:.2f}x", flush=True)
        cells = " ".join(
            f"{np.mean(scores[n]):7.2f}" if scores[n] else "      –" for n in names
        )  # fmt: skip
        print(f"{preset:10} {'ORTALAMA':16} {cells}   {np.mean(speeds):.2f}x\n", flush=True)


if __name__ == "__main__":
    main()
