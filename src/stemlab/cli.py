"""Komut satırı: ``stemlab separate | transcribe | serve | presets``."""

from __future__ import annotations

import argparse
import errno
import logging
import math
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from . import __version__, export, paths
from .scratch import DiskSpaceError
from .types import (
    MAIN_STEMS,
    SUBSTEM_PARENTS,
    ExportOptions,
    JobCancelled,
    ProgressEvent,
    SeparationOptions,
    StemFile,
)


def _gain(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    try:
        if name not in (*MAIN_STEMS, *SUBSTEM_PARENTS):
            raise ValueError
        if not math.isfinite(float(value)):
            raise ValueError
        return name, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"beklenen biçim KANAL=dB, ör. vocals=-3 ({text!r})"
        ) from None


def _tempo(text: str) -> float | str:
    if text in ("half", "double"):
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"beklenen: vuruş/dakika sayısı, half ya da double ({text!r})"
        ) from None


def _key(text: str) -> tuple[int, str]:
    from .transcribe.song import parse_key

    try:
        return parse_key(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _semitones(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not -12 <= value <= 12:
        raise argparse.ArgumentTypeError("-12 ile 12 arasında bir sayı olmalı")
    return value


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
    sep.add_argument(
        "--split-other", action="store_true",
        help="diğer kanalından üflemeli, yaylı ve orgu da ayır",
    )  # fmt: skip
    sep.add_argument(
        "--auto", action="store_true",
        help="vokali ve diğer kanalını kendiliğinden alt kanallarına ayır; davul için --split-drums",
    )  # fmt: skip
    sep.add_argument(
        "--pitch", type=_semitones, default=0.0, metavar="YARIM_TON",
        help="tonu değiştir, süre aynı kalır (-12..12, kesirli olabilir); davullar değişmez",
    )  # fmt: skip
    sep.add_argument("--pitch-drums", action="store_true", help="davulların tonunu da değiştir")
    sep.add_argument(
        "--plain-voice", action="store_true",
        help="ton değişirken vokalin ses rengini koruma",
    )  # fmt: skip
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

    notes = commands.add_parser(
        "transcribe", help="ayrılmış kanallardan nota, akor, tab, ton ve tempo çıkar"
    )
    notes.add_argument(
        "input", type=Path, help="'separate' çıktısı klasör (<şarkı> - <kanal>.wav/.flac)"
    )
    notes.add_argument("-o", "--output", type=Path, required=True, help="çıktı klasörü")
    notes.add_argument(
        "--grid", type=int, choices=(8, 16, 32), default=16,
        help="nota yazımındaki en kısa değer: 1/8, 1/16 (varsayılan) ya da 1/32",
    )  # fmt: skip
    notes.add_argument(
        "--raw-timing", action="store_true",
        help="MIDI'de notaları ızgaraya oturtma, kayıttaki zamanlarıyla yaz",
    )  # fmt: skip
    notes.add_argument(
        "--chords", choices=("detailed", "simple"), default="detailed",
        help="akor ayrıntısı: detailed (Lasus4, Dom7; varsayılan) ya da simple (majör, minör, 5'li)",
    )  # fmt: skip
    notes.add_argument(
        "--chord-names", choices=("tr", "en"), default="tr",
        help="akor adları: tr (Rem, Sib; varsayılan) ya da en (Dm, Bb)",
    )  # fmt: skip
    notes.add_argument(
        "--no-chord-model", action="store_true",
        help="akorlarda hazır modeli kullanma, yalnız ses tayfına bak (model ilk kullanımda iner, 9 MB)",
    )  # fmt: skip
    notes.add_argument(
        "--no-guitar", action="store_true",
        help="gitar notasını atla (şarkının süresinin üçte biri kadar sürer, ilkinde model iner)",
    )  # fmt: skip
    notes.add_argument("--no-piano", action="store_true", help="piyano notasını atla")
    notes.add_argument(
        "--fewer-notes", action="store_true",
        help="gitar ve piyanoda yalnız belirgin notaları yaz",
    )  # fmt: skip
    notes.add_argument(
        "--tempo", type=_tempo, metavar="SAYI|half|double",
        help="tempoyu elle ver: vuruş/dakika ya da bulunanın yarısı / iki katı",
    )  # fmt: skip
    notes.add_argument(
        "--beats-per-bar", type=int, choices=(3, 4, 6), help="ölçüdeki vuruş sayısını elle ver"
    )
    notes.add_argument(
        "--bar-shift", type=int, default=0, metavar="VURUŞ",
        help="ölçü başlarını bu kadar vuruş ileri al (geri almak için eksi sayı)",
    )  # fmt: skip
    notes.add_argument(
        "--key", type=_key, metavar="TON",
        help="tonu elle ver: C, Am, F#m, Bb ya da Do, Lam, Fa#m, Sib",
    )  # fmt: skip

    serve = commands.add_parser("serve", help="web arayüzünü ve HTTP API'yi başlat")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, help="varsayılan 8000; çevrimiçi kipte 47615")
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


def _free_name(names: list[str], out_dir: Path, options: ExportOptions) -> str:
    """Var olan hiçbir dosyanın üzerine yazmayan dosya adı öneki: "şarkı", "şarkı (2)", …"""
    base, number = options.base_name, 1
    while True:
        candidate = base if number == 1 else f"{export.safe_name(base)[:80]} ({number})"
        planned = export.output_paths(names, out_dir, replace(options, base_name=candidate))
        if not any(path.exists() for path in planned):
            return candidate
        number += 1


def _family(name: str) -> str:
    """Kanalın en üstteki atası (ör. kick → drums)."""
    seen = {name}
    while (parent := SUBSTEM_PARENTS.get(name)) is not None and parent not in seen:
        seen.add(parent)
        name = parent
    return name


def _shift(
    stems: list[StemFile], semitones: float, drums: bool, keep_voice: bool, folder: Path
) -> list[StemFile]:
    """Kanalların tonu değiştirilmiş kopyalarını ``folder`` içine yazar; boş kanal ve
    (istenmedikçe) davullar olduğu gibi kalır."""
    import soundfile as sf

    from . import audio, pitch

    shifted: list[StemFile] = []
    for stem in stems:
        family = _family(stem.name)
        if stem.silent or (family == "drums" and not drums):
            shifted.append(stem)
            continue
        print(f"Ton değiştiriliyor: {stem.name}", file=sys.stderr)
        data, rate = sf.read(str(stem.path), dtype="float32", always_2d=True)
        result = pitch.shift(data, rate, semitones, keep_voice and family == "vocals")
        target = folder / f"ton {stem.name}.wav"
        meter = audio.write_float_wav(target, [result], rate, data.shape[1], len(data))
        shifted.append(replace(stem, path=target, peak=meter.peak, rms_db=meter.rms_db))
    return shifted


def _use_gpu_pack() -> None:
    """Kurulu NVIDIA paketini torch yüklenmeden önce dener; sorun olursa işlemciyle sürer."""
    try:
        from . import gpu_pack

        gpu_pack.ensure_usable()
    except Exception as exc:  # noqa: BLE001
        print(f"Uyarı: NVIDIA hızlandırma paketi denetlenemedi: {exc}", file=sys.stderr)


def _describe(error: BaseException) -> str:
    """Hatanın tek satırlık Türkçe açıklaması."""
    if isinstance(error, DiskSpaceError) or not isinstance(error, OSError):
        return str(error) or type(error).__name__
    if error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112):
        text = "Diskte yer kalmadı"
    elif isinstance(error, PermissionError):
        text = "Erişim izni yok ya da dosya başka bir programda açık"
    elif isinstance(error, (FileExistsError, NotADirectoryError)):
        text = "Çıktı yolu bir klasör değil"
    elif isinstance(error, FileNotFoundError):
        text = "Dosya ya da klasör bulunamadı"
    else:
        text = f"Dosya ya da ağ hatası ({error.strerror or error})"
    return f"{text}: {error.filename}" if error.filename else f"{text}."


def _separate(args: argparse.Namespace) -> int:
    from . import pipeline
    from .engine import StemEngine, get_engine

    options = SeparationOptions(
        args.preset,
        args.split_drums,
        args.split_vocals,
        args.device,
        split_other=args.split_other,
        auto_split=args.auto,
    )
    produced = pipeline.stem_names(options)
    if args.stems is not None:
        wanted = list(dict.fromkeys(n.strip() for n in args.stems.split(",") if n.strip()))
        unknown = [name for name in wanted if name not in produced]
        if unknown:
            raise ValueError(f"Bu ayarla üretilmeyen kanal: {', '.join(unknown)}")
    elif args.layout == "separate":
        wanted = produced
    else:
        wanted = list(MAIN_STEMS)  # alt kanallar üst kanalla birlikte iki kez sayılmasın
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
    # Ayırma dakikalar sürer; dışa aktarma isteğindeki hatalar ondan önce bildirilmeli.
    export.check(wanted, export_options)
    if not args.input.is_file():
        raise ValueError(f"Dosya bulunamadı: {args.input}")
    if not all(shutil.which(tool) for tool in (paths.ffmpeg_exe(), paths.ffprobe_exe())):
        raise ValueError("ffmpeg/ffprobe bulunamadı; ffmpeg kurun.")

    engine = get_engine()
    assert isinstance(engine, StemEngine)
    export.check(wanted, export_options, engine.probe(args.input))

    args.output.mkdir(parents=True, exist_ok=True)
    failure: Exception | None = None
    with tempfile.TemporaryDirectory(
        dir=args.output, prefix=".stemlab-", ignore_cleanup_errors=True
    ) as tmp:
        result = engine.separate(args.input, Path(tmp), options, progress=_print_progress)
        if sys.stderr.isatty():
            print(file=sys.stderr)
        by_name = {stem.name: stem for stem in result.stems}
        # Şarkıda bulunmayan enstrümanın alt kanalı üretilmez.
        missing = [name for name in wanted if name not in by_name]
        if missing and args.stems is not None:
            print(f"Uyarı: bu şarkıda bulunamadı: {', '.join(missing)}", file=sys.stderr)
        wanted = [name for name in wanted if name in by_name]
        produced = [stem.name for stem in result.stems]
        if not wanted:
            raise ValueError("İstenen kanalların hiçbiri bu şarkıda bulunamadı.")
        chosen = [by_name[name] for name in wanted]
        if args.pitch:
            chosen = _shift(chosen, args.pitch, args.pitch_drums, not args.plain_voice, Path(tmp))
        export_options.base_name = _free_name(wanted, args.output, export_options)
        warnings: list[str] = []
        try:
            files, warnings = engine.export_with_warnings(chosen, args.output, export_options)
        except Exception as exc:  # noqa: BLE001 - uzun süren ayırmanın sonucu yitirilmesin
            failure = exc
            # Bu adlar az önce boştu; var olanlar yarıda kalan aktarımın dosyalarıdır.
            for path in export.output_paths(wanted, args.output, export_options):
                path.unlink(missing_ok=True)
            raw = ExportOptions(format="wav", base_name=args.input.stem)
            raw.base_name = _free_name(produced, args.output, raw)
            files = export.output_paths(produced, args.output, raw)
            for name, target in zip(produced, files, strict=True):
                os.replace(by_name[name].path, target)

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
    if failure is not None:
        print(
            f"Hata: dışa aktarılamadı: {_describe(failure)}\n"
            "Ayrılan kanallar 32 bit WAV olarak çıktı klasöründe bırakıldı.",
            file=sys.stderr,
        )
        return 1
    return 0


def _print_step(message: str, fraction: float | None = None) -> None:
    """Aşama başında bir satır; ekranda (dosyaya yönlendirilmemişse) uzun aşamanın yüzdesi de."""
    if sys.stderr.isatty() and fraction is not None:
        end = "\n" if fraction >= 1 else ""
        print(f"\r{f'{message} (%{100 * fraction:.0f})':<72}", end=end, file=sys.stderr, flush=True)
    elif fraction is None:
        print(message, file=sys.stderr, flush=True)


def _transcribe(args: argparse.Namespace) -> int:
    from .transcribe import transcribe_folder
    from .transcribe.song import Overrides

    results = transcribe_folder(
        args.input, args.output, args.grid, args.raw_timing,
        chord_names=args.chord_names,
        chord_detail="basit" if args.chords == "simple" else "ayrıntılı",
        progress=_print_step,
        guitar=not args.no_guitar, piano=not args.no_piano, fewer_notes=args.fewer_notes,
        chord_model=not args.no_chord_model,
        overrides=Overrides(args.tempo, args.beats_per_bar, args.bar_shift, args.key),
    )  # fmt: skip
    for result in results.values():
        print(result.summary)
        for path in result.files:
            print(path)
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server.app import create_app
    from .server.online import ONLINE_PORT, OnlineConfigError, is_online

    try:
        online = is_online()
        app = create_app(data_dir=args.data_dir, bind_host=args.host)
    except OnlineConfigError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2
    port = args.port if args.port is not None else (ONLINE_PORT if online else 8000)
    # Açık /events akışları Ctrl+C'yi bekletmesin.
    uvicorn.run(app, host=args.host, port=port, timeout_graceful_shutdown=3)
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
        if args.command in ("separate", "serve"):
            _use_gpu_pack()
        if args.command == "separate":
            return _separate(args)
        if args.command == "transcribe":
            return _transcribe(args)
        if args.command == "serve":
            return _serve(args)
        return _presets()
    except (KeyboardInterrupt, JobCancelled):
        print("\nİptal edildi.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"\nHata: {_describe(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
