"""Nota sonucunun saklanan hâli: ses yeniden incelenmeden düzeltmek ve yeniden yazmak için."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from .. import __version__
from .chords import Chord
from .folder import Transcription
from .song import Overrides
from .types import KeyGuess, Note, SongInfo

_FORMAT = 1


@dataclass
class Saved:
    result: Transcription  # ``chords`` elle düzeltilmiş hâlidir; dosya yolları saklanmaz
    found: list[Chord]  # programın bulduğu akorlar
    song: str  # dosya adlarındaki şarkı adı
    version: str = __version__  # sonucu üreten program sürümü


def save(path: Path, saved: Saved, raw: Mapping[str, Sequence[Note]]) -> None:
    """``raw``: sonucun kullandığı ve önceden çıkarılmış bütün bölümlerin notaları."""
    result = saved.result
    record = {
        "format": _FORMAT,
        "version": saved.version,
        "song": saved.song,
        "info": asdict(result.info),
        "detected": result.detected and asdict(result.detected),
        "overrides": asdict(result.overrides),
        "parts": list(result.notes),
        "raw": {name: _rows(notes, Note) for name, notes in raw.items()},
        "notices": result.notices,
        "chord_method": result.chord_method,
        "chords": _rows(result.chords, Chord),
        "found": _rows(saved.found, Chord),
    }
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def load(path: Path) -> Saved:
    """Dosya yoksa ``OSError``, içeriği okunamıyorsa ``ValueError``."""
    try:
        record = json.loads(path.read_text("utf-8"))
        if record["format"] != _FORMAT:
            raise ValueError("Başka sürümün kaydı.")
        raw = {name: _objects(rows, Note) for name, rows in record["raw"].items()}
        given = record["overrides"]
        detected = record["detected"]
        result = Transcription(
            info=_info(record["info"]),
            notes={name: raw[name] for name in record["parts"]},
            chords=_objects(record["chords"], Chord),
            chord_method=record["chord_method"],
            overrides=Overrides(**{**given, "key": given["key"] and tuple(given["key"])}),
            detected=detected and _info(detected),
            notices=record["notices"],
            raw=raw,
        )
        found = _objects(record["found"], Chord)
        return Saved(result, found, record["song"], record["version"])
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Nota kaydı okunamadı: {exc}") from exc


def _rows(items: Sequence, kind: type) -> list[list]:
    """Alan adları her satırda yinelenmesin diye yalnız değerler, ``kind``'ın alan sırasıyla."""
    names = [f.name for f in fields(kind)]
    return [names, *([_plain(getattr(item, name)) for name in names] for item in items)]


def _plain(value):
    return value.item() if hasattr(value, "item") else value  # numpy sayısı


def _objects(rows: list[list], kind: type) -> list:
    names, *values = rows
    return [kind(**dict(zip(names, row, strict=True))) for row in values]


def _info(record: dict) -> SongInfo:
    info = SongInfo(**record)
    return replace(
        info,
        beats=tuple(info.beats),
        alternatives=tuple(KeyGuess(**guess) for guess in info.alternatives),
    )
