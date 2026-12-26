"""Çok parçalı form gövdesini belleğe almadan doğrudan diske yazar.

Starlette'in ``UploadFile`` yolu gövdeyi önce sistemin geçici klasörüne yazar ve
boyut sınırını ancak gövde bittikten sonra denetlemeye izin verir; burada sınır
akış sırasında uygulanır ve dosya tek kez yazılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header

from . import fsutil
from .storage import safe_extension, safe_filename

_FLUSH_BYTES = 1024 * 1024
_MAX_OPTIONS_BYTES = 64 * 1024
_FORM_OVERHEAD = 1024 * 1024  # sınır satırları ve küçük alanlar için pay


@dataclass
class Upload:
    path: Path
    filename: str
    options: str | None


class _FormSink:
    """Ayrıştırıcı geri çağrıları: ``file`` parçasını tampona, ``options``'ı metne ayırır."""

    def __init__(self) -> None:
        self.file_buffer = bytearray()
        self.options_buffer = bytearray()
        self.filename: str | None = None
        self.has_options = False
        self.finished = False
        self._target: bytearray | None = None
        self._headers: dict[bytes, bytes] = {}
        self._field = b""
        self._value = b""

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self._part_begin,
            "on_header_field": self._header_field,
            "on_header_value": self._header_value,
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
            "on_part_data": self._part_data,
            "on_end": self._end,
        }

    def _part_begin(self) -> None:
        self._target = None
        self._headers = {}

    def _header_field(self, data: bytes, start: int, end: int) -> None:
        self._field += data[start:end]

    def _header_value(self, data: bytes, start: int, end: int) -> None:
        self._value += data[start:end]

    def _header_end(self) -> None:
        self._headers[self._field.lower()] = self._value
        self._field = self._value = b""

    def _headers_finished(self) -> None:
        _, params = parse_options_header(self._headers.get(b"content-disposition", b""))
        name = params.get(b"name")
        if name == b"file" and self.filename is None:
            raw = params.get(b"filename", b"").decode("utf-8", "replace")
            self.filename = safe_filename(raw.replace("%22", '"'))
            self._target = self.file_buffer
        elif name == b"options" and not self.has_options:
            self.has_options = True
            self._target = self.options_buffer

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        if self._target is not None:
            self._target += data[start:end]

    def _end(self) -> None:
        self.finished = True


async def receive_upload(request: Request, directory: Path, max_bytes: int) -> Upload:
    """Yüklemeyi ``directory/source.<uzantı>`` olarak yazar."""
    too_large = HTTPException(
        413, f"Dosya çok büyük. En fazla {round(max_bytes / 1024 / 1024, 1):g} MB yüklenebilir."
    )
    broken = HTTPException(400, "Yükleme eksik ya da bozuk geldi. Lütfen yeniden deneyin.")

    content_type, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise HTTPException(422, "İstek multipart/form-data biçiminde olmalı.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes + _FORM_OVERHEAD:
        raise too_large

    sink = _FormSink()
    temporary = directory / "upload.part"
    received = written = 0
    try:
        parser = MultipartParser(boundary, sink.callbacks())
        with await run_in_threadpool(open, temporary, "wb") as out:
            async for chunk in request.stream():
                received += len(chunk)
                if received > max_bytes + _FORM_OVERHEAD:
                    raise too_large
                if chunk:
                    parser.write(chunk)
                if written + len(sink.file_buffer) > max_bytes:
                    raise too_large
                if len(sink.options_buffer) > _MAX_OPTIONS_BYTES:
                    raise HTTPException(422, "'options' alanı çok uzun.")
                if len(sink.file_buffer) >= _FLUSH_BYTES:
                    written += await run_in_threadpool(out.write, sink.file_buffer)
                    sink.file_buffer.clear()
            written += await run_in_threadpool(out.write, sink.file_buffer)
    except FormParserError as exc:
        raise broken from exc
    if not sink.finished:
        raise broken
    if sink.filename is None:
        raise HTTPException(422, "'file' alanında bir ses dosyası gönderilmeli.")
    if written == 0:
        raise HTTPException(400, "Yüklenen dosya boş.")
    try:
        options = sink.options_buffer.decode("utf-8") if sink.has_options else None
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "'options' alanı UTF-8 JSON olmalı.") from exc
    path = directory / f"source{safe_extension(sink.filename)}"
    await run_in_threadpool(fsutil.replace, temporary, path)
    return Upload(path=path, filename=sink.filename, options=options)
