"""Komut satırı: ``stemlab separate | serve | presets``."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__, paths
from .types import (
    DRUM_SUBSTEMS,
    MAIN_STEMS,
    VOCAL_SUBSTEMS,
    ExportOptions,
    JobCancelled,
    ProgressEvent,
    SeparationOptions,
)


def _gain(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    try:
        if name not in MAIN_STEMS + DRUM_SUBSTEMS + VOCAL_SUBSTEMS:
            raise ValueError
        return name, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"beklenen biçim KANAL=dB, ör. vocals=-3 ({text!r})"
        ) from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stemlab", description="Müzik dosyalarını enstrüman kanallarına ayırır."
    )
    parser.add_argument("--version", action="version", version=f"stemlab {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    sep = commands.add_parser("separate", help="bir ses dosyasını kanallara ayır")
    sep.add_argument("input", type=Path, help="ses dosyası")
    sep.add_argument("-o", "--output", type=Path, required=True, help="çıktı klasörü")
    sep.add_argument("--preset", choices=("fast", "balanced", "studio"), default="balanced")
    sep.add_argument("--split-drums", action="store_true", help="davulu parçalarına da ayır")
    sep.add_argument("--split-vocals", action="store_true", help="ana/geri vokali de ayır")
    sep.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    sep.add_argument("--stems", help="yazılacak kanallar, virgülle (varsayılan: tümü)")
    sep.add_argument(
        "--format", choices=("wav", "flac", "aiff", "mp3", "m4a", "ogg"), default="wav"
    )
    sep.add_argument("--bit-depth", choices=("16", "24", "32f"), default="24")
    sep.add_argument("--sample-rate", type=int, help="Hz (varsayılan: kaynakla aynı)")
    sep.add_argument("--bitrate", type=int, default=320, help="kb/sn (mp3/m4a/ogg)")
    sep.add_argument(
        "--layout", choices=("separate", "multichannel", "mixdown"), default="separate"
    )
    sep.add_argument(
        "--gain", type=_gain, action="append", default=[], metavar="KANAL=dB",
        help="mixdown için kanal kazancı; yinelenebilir",
    )  # fmt: skip
    sep.add_argument("--no-dither", action="store_true", help="16 bit'te dither uygulama")

    serve = commands.add_parser("serve", help="web arayüzünü ve HTTP API'yi başlat")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--data-dir", type=Path, help="iş klasörü (varsayılan: kullanıcı veri klasörü)"
    )

    commands.add_parser("presets", help="ön ayarları listele")
    return parser


def _print_progress(event: ProgressEvent) -> None:
    line = f"%{event.fraction * 100:5.1f}  {event.message}"
    if sys.stderr.isatty():
        # Eski Windows konsolu ANSI kodlarını tanımaz; satırı boşlukla temizle.
        print(f"\r{line:<72}", end="", file=sys.stderr, flush=True)
    else:
        print(line, file=sys.stderr, flush=True)


def _separate(args: argparse.Namespace) -> int:
    from .engine import StemEngine, get_engine

    engine = get_engine()
    assert isinstance(engine, StemEngine)
    produced = list(MAIN_STEMS)
    if args.split_drums:
        produced += DRUM_SUBSTEMS
    if args.split_vocals:
        produced += VOCAL_SUBSTEMS
    if args.stems:
        wanted = [name.strip() for name in args.stems.split(",") if name.strip()]
        unknown = [name for name in wanted if name not in produced]
        if unknown:
            raise ValueError(f"Bu ayarla üretilmeyen kanal: {', '.join(unknown)}")
    elif args.layout == "separate":
        wanted = produced
    else:
        wanted = list(MAIN_STEMS)  # alt kanallar üst kanalla birlikte iki kez sayılmasın
    if not args.input.is_file():
        raise ValueError(f"Dosya bulunamadı: {args.input}")

    if not all(shutil.which(tool) for tool in (paths.ffmpeg_exe(), paths.ffprobe_exe())):
        raise ValueError("ffmpeg/ffprobe bulunamadı; ffmpeg kurun.")

    args.output.mkdir(parents=True, exist_ok=True)
    options = SeparationOptions(args.preset, args.split_drums, args.split_vocals, args.device)
    export_options = ExportOptions(
        format=args.format,
        bit_depth=args.bit_depth,
        sample_rate=args.sample_rate,
        bitrate_kbps=args.bitrate,
        layout=args.layout,
        gains_db=dict(args.gain),
        dither=not args.no_dither,
        base_name=args.input.stem,
    )
    with tempfile.TemporaryDirectory(
        dir=args.output, prefix=".stemlab-", ignore_cleanup_errors=True
    ) as tmp:
        result = engine.separate(args.input, Path(tmp), options, progress=_print_progress)
        if sys.stderr.isatty():
            print(file=sys.stderr)
        by_name = {stem.name: stem for stem in result.stems}
        chosen = [by_name[name] for name in wanted]
        files, warnings = engine.export_with_warnings(chosen, args.output, export_options)

    for stem in result.stems:
        note = "  (boş)" if stem.silent else ""
        indent = "  " if stem.parent else ""
        print(f"{indent + stem.name:16} RMS {stem.rms_db:7.1f} dB  tepe {stem.peak:.3f}{note}")
    print(
        f"Süre {result.elapsed_seconds:.1f} sn · aygıt {result.device} · "
        f"toplam hatası {result.reconstruction_error_db:.1f} dBFS"
    )
    for message in dict.fromkeys(result.warnings + warnings):
        print(f"Uyarı: {message}", file=sys.stderr)
    for path in files:
        print(path)
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server.app import create_app

    # Açık /events akışları Ctrl+C'yi bekletmesin.
    uvicorn.run(
        create_app(data_dir=args.data_dir, bind_host=args.host),
        host=args.host, port=args.port, timeout_graceful_shutdown=3,
    )  # fmt: skip
    return 0


def _presets() -> int:
    from .engine import get_engine

    for preset in get_engine().list_presets():
        print(f"{preset.id:10} {preset.label:10} ~{preset.relative_speed:g}x süre (CPU)")
        print(f"{'':10} {preset.description}")
        print(f"{'':10} modeller: {', '.join(preset.models)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # Eski kod sayfalı Windows konsolunda Türkçe harf yazdırmak hata vermesin.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    try:
        if args.command == "separate":
            return _separate(args)
        if args.command == "serve":
            return _serve(args)
        return _presets()
    except (KeyboardInterrupt, JobCancelled):
        print("\nİptal edildi.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError) as exc:
        print(f"\nHata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
