"""Nota çıkarma: iş başına arka planda üretim, özetin ve dosyaların ömrü.

Üretim geçici klasörde yapılır, bitince ``notes/<sürüm>/`` olarak iş klasörüne taşınır.
Kayıt ``notes.json``'dadır: hazır sonucun klasörü ve özeti, bir de üretimin sürüp sürmediği.
Yeniden çıkarma bitene kadar eski sonuç yerinde kalır. Sonuç klasöründeki ``kaynak.json``
(``transcribe.saved``) indirilmez: ızgaraya oturtulmamış notalar ile akorları tutar. Tempo, ölçü
ya da ton elle değişince notalar oradan alınır; akor düzeltilince dosyalar oradan yeniden yazılır.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import shutil
import threading
import time
import uuid
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from fastapi import HTTPException
from starlette.responses import FileResponse

from stemlab import __version__
from stemlab.transcribe import Chord, SongInfo, Transcription, saved, transcribe_stems
from stemlab.transcribe.chords import ChordEdit, edit_chords, keep_edits
from stemlab.transcribe.folder import POLYPHONIC, rewrite
from stemlab.transcribe.polyphonic import default_threads
from stemlab.transcribe.song import Overrides
from stemlab.types import MAIN_STEMS, SUBSTEM_PARENTS, JobCancelled

from . import fsutil
from .exports import TemporaryFileResponse, disk_is_full
from .schemas import (
    ChordEditIn,
    ChordOut,
    DetectedOut,
    Job,
    KeyOut,
    NoteFileOut,
    NotePartOut,
    NotesKey,
    NotesOut,
    NotesOverrides,
    NotesRequest,
    NotesSummary,
    finite,
)
from .storage import Storage, safe_base_name

log = logging.getLogger("stemlab.server")

INTERRUPTED = "Program kapandığı için nota çıkarma yarıda kaldı. Yeniden başlatın."
NO_LIBRARY = (
    "Nota çıkarma için gereken 'librosa' kitaplığı bu kurulumda yok. stemlab'i yeniden kurun."
)
# Bas, vokal ve davul her sonuçta sayısıyla yer alır; gitar ve piyano yalnız yazıldıysa.
PARTS = ("bas", "vokal", "davul")
_KNOWN = (*MAIN_STEMS, *SUBSTEM_PARENTS)
# Motorun aşama iletisinin ilk sözcüğü → gösterilen metin ve süre payı (4 dakikalık şarkıda
# ölçüldü). İlk beş aşamanın toplamı 1'dir; gitar ve piyano ağları çok daha uzun sürer.
_STAGES = {
    "ton": ("Ton, tempo ve ölçü bulunuyor", 0.28),
    "bas": ("Bas notaları yazılıyor", 0.09),
    "akorlar": ("Akorlar bulunuyor", 0.41),
    "vokal": ("Vokal notaları yazılıyor", 0.10),
    "davul": ("Davul notaları yazılıyor", 0.12),
    "gitar": ("Gitar notaları yazılıyor", 3.1),
    "piyano": ("Piyano notaları yazılıyor", 3.1),
}
_DOWNLOADING = "model indiriliyor"
_SAVED = "kaynak.json"
NOT_CORRECTABLE = (
    "Bu sonuç önceki sürümle çıkarıldı; akorlarını düzeltmek için notaları yeniden çıkarın."
)
# Motor komut satırı seçeneğini söyler; pencerede karşılığı olan ayar yazılır.
_CLI_HINT = "ayırmayı --split-drums ile yapın"
_UI_HINT = "şarkıyı davulu parçalarına bölerek yeniden ayırın"
_MEDIA_TYPES = {
    ".mid": "audio/midi",
    ".musicxml": "application/vnd.recordare.musicxml+xml",
    ".txt": "text/plain; charset=utf-8",
}


@dataclass(eq=False)
class _Run:
    job: Job
    options: NotesRequest
    cancel: threading.Event = field(default_factory=threading.Event)
    started: float | None = None  # None: sırada
    stage: str = "ton"
    stage_started: float = 0.0
    fraction: float | None = None  # aşamanın biten bölümü; motor bildirmiyorsa süreden tahmin
    download: str = ""  # model iniyorsa iletisi
    quick_seconds: float | None = None  # gitar ve piyanodan önceki aşamaların süresi
    before: saved.Saved | None = None  # notaları yeniden kullanılan önceki sonuç

    @property
    def known(self) -> dict:
        return self.before.result.raw if self.before is not None else {}

    @property
    def stages(self) -> list[str]:
        present = {s.name for s in self.job.stems if not s.silent}
        wanted = {"guitar": self.options.guitar, "piano": self.options.piano}
        return [
            name for name in _STAGES
            if name not in self.known
            and ((stem := POLYPHONIC.get(name)) is None or stem in present and wanted[stem])
        ]  # fmt: skip


@dataclass(eq=False)
class _State:
    """Bir işin nota durumu. Alanları ``NotesManager._lock`` altında değişir."""

    folder: str | None = None  # hazır sonucun ``notes/`` içindeki klasörü
    summary: NotesSummary | None = None
    run: _Run | None = None
    error: str | None = None


class NotesManager:
    """Aynı anda tek şarkı işlenir: motor yaklaşık bir çekirdek kullanır, böylece süren
    ayırmaya ve oynatmaya yer kalır. Gitar ve piyano ağları en çok dört çekirdek kullanır;
    ``separating`` doğruyken çekirdeklerin dörtte birine iner."""

    def __init__(self, storage: Storage, separating: Callable[[], bool] = lambda: False) -> None:
        self._storage = storage
        self._separating = separating
        self._lock = threading.RLock()
        self._states: dict[str, _State] = {}
        self._deleted: set[str] = set()
        self._queue: deque[_Run] = deque()
        self._active: _Run | None = None
        self._editing = threading.Lock()  # akor düzeltmeleri sırayla yazılır
        self._idle = threading.Condition(self._lock)
        self._stopping = False
        # Bir saniyelik sesin ilk beş aşamadaki işlenme süresi; her üretimde güncellenir
        self._pace = 0.10

    # -- yaşam döngüsü ----------------------------------------------------------
    def stop(self, timeout: float = 5.0) -> None:
        """Üretimi bırakır. Motor yalnızca aşama aralarında durabilir; en çok ``timeout``
        beklenir, sonra bitse de sonucu yazılmaz."""
        with self._lock:
            self._stopping = True
            self._queue.clear()
            if self._active is not None:
                self._active.cancel.set()
            self._idle.wait_for(lambda: self._active is None, timeout)

    def is_busy(self) -> bool:
        with self._lock:
            running = self._active is not None and not self._active.cancel.is_set()
            return running or bool(self._queue)

    def forget(self, job_id: str) -> None:
        """İş siliniyor: üretimi iptal eder, yenisini engeller. Dosyalar iş klasörüyle gider."""
        with self._lock:
            self._deleted.add(job_id)
            state = self._states.pop(job_id, None)
            if state is not None:
                self._drop(state)

    # -- işlemler ---------------------------------------------------------------
    def status(self, job: Job) -> NotesOut:
        with self._lock:
            return self._describe(self._state(job))

    def start(self, job: Job, options: NotesRequest | None = None) -> NotesOut:
        """Üretimi sıraya koyar; zaten sürüyorsa bir şey yapmaz."""
        with self._lock:
            state = self._state(job)
            if state.run is None:
                if importlib.util.find_spec("librosa") is None:
                    raise HTTPException(503, NO_LIBRARY)
                self._save(job.id, state, running=True)
                state.run, state.error = _Run(job, options or NotesRequest()), None
                self._queue.append(state.run)
                self._pump()
            return self._describe(state)

    def cancel(self, job: Job) -> NotesOut:
        """Süren üretimi (ya da hata bildirimini) kaldırır; varsa önceki sonuç kalır."""
        with self._lock:
            state = self._state(job)
            if state.run is not None or state.error is not None:
                self._drop(state)
                state.error = None
                self._save(job.id, state)
            return self._describe(state)

    def edit_chords(self, job: Job, edits: list[ChordEditIn] | None) -> NotesOut:
        """Akorları değiştirir, akor taşıyan bütün dosyaları yeniden yazar; ses incelenmez."""
        with self._editing:
            with self._lock:
                state = self._state(job)
                if state.run is not None:
                    raise HTTPException(409, "Notalar yeniden çıkarılırken akorlar düzeltilemez.")
                if state.folder is None or state.summary is None:
                    raise HTTPException(409, "Bu şarkının notaları henüz çıkarılmadı.")
                source = self._folder(job.id) / state.folder / _SAVED
            before = self._saved(source)
            if before is None or not before.found:
                raise HTTPException(409, NOT_CORRECTABLE)
            chords = before.found
            if edits is not None:
                wanted = [ChordEdit(e.beats, e.root, e.quality, e.bass) for e in edits]
                try:
                    chords = edit_chords(before.found, wanted, before.result.info)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from None
            workdir = self._storage.new_tmp("notes")
            try:
                out_dir = workdir / "out"
                result = rewrite(before.result, before.song, out_dir, chords)
                after = replace(before, result=result)
                saved.save(out_dir / _SAVED, after, result.raw)
                summary = _summarize(result, out_dir)
                with self._lock:
                    if self._state(job) is not state or state.run is not None:
                        raise HTTPException(409, "Notalar bu sırada değişti; yeniden deneyin.")
                    return self._describe(self._replace(job.id, out_dir, summary))
            finally:
                self._storage.janitor.discard(workdir)

    @staticmethod
    def _saved(path: Path) -> saved.Saved | None:
        try:
            return saved.load(path)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.warning("Saklanan notalar okunamadı: %s (%s)", path, exc)
            return None

    def _replace(self, job_id: str, out_dir: Path, summary: NotesSummary) -> _State:
        """Kilit altında: üretilmiş klasörü geçerli sonuç yapar, eskisini siler."""
        name = uuid.uuid4().hex[:8]
        self._folder(job_id).mkdir(exist_ok=True)
        fsutil.replace(out_dir, self._folder(job_id) / name)
        ready = _State(folder=name, summary=summary)
        self._save(job_id, ready)
        self._states[job_id] = ready
        self._clean(job_id, ready)
        return ready

    # -- dosyalar ---------------------------------------------------------------
    def tab(self, job: Job, part: str = "bas") -> str:
        folder, files = self._ready(job)
        name = next((f.name for f in files if f.kind == "tab" and f.part == part), None)
        if name is None:
            raise HTTPException(404, f"Bu şarkı için {part} tabı yazılmadı.")
        return self._existing(folder / name).read_text("utf-8")

    def download(self, job: Job, name: str) -> FileResponse:
        folder, files = self._ready(job)
        if name not in {f.name for f in files}:
            raise HTTPException(404, "Böyle bir nota dosyası yok.")
        path = self._existing(folder / name)
        return FileResponse(
            path,
            filename=name,
            media_type=_MEDIA_TYPES[path.suffix],
            headers={"Cache-Control": "no-store"},  # yeniden çıkarılınca aynı adla değişir
        )

    def archive(self, job: Job) -> FileResponse:
        folder, files = self._ready(job)
        workdir = self._storage.new_tmp("notes")
        try:
            target = workdir / f"{safe_base_name(job.filename)} - notalar.zip"
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
                for file in files:
                    archive.write(self._existing(folder / file.name), file.name)
            return TemporaryFileResponse(target, workdir, self._storage.janitor)
        except BaseException:
            self._storage.janitor.discard(workdir)
            raise

    def copy(self, job: Job, names: list[str] | None, target: Path) -> list[Path]:
        """Seçilen dosyaların (``None`` = hepsi) kopyalarını ``target`` içine yazar."""
        folder, files = self._ready(job)
        known = [f.name for f in files]
        if names is not None and (not names or not set(names) <= set(known)):
            raise HTTPException(404, "Böyle bir nota dosyası yok.")
        chosen = known if names is None else dict.fromkeys(names)
        return [Path(shutil.copyfile(self._existing(folder / n), target / n)) for n in chosen]

    def _ready(self, job: Job) -> tuple[Path, list[NoteFileOut]]:
        with self._lock:
            state = self._state(job)
            if state.folder is None or state.summary is None:
                raise HTTPException(409, "Bu şarkının notaları henüz çıkarılmadı.")
            return self._folder(job.id) / state.folder, state.summary.files

    @staticmethod
    def _existing(path: Path) -> Path:
        if not path.is_file():
            raise HTTPException(404, "Nota dosyası diskte bulunamadı. Notaları yeniden çıkarın.")
        return path

    # -- durum (hepsi kilit altında) --------------------------------------------------
    def _state(self, job: Job) -> _State:
        if job.id in self._deleted:
            raise HTTPException(404, "İş bulunamadı.")
        state = self._states.get(job.id)
        if state is None:
            state = self._states[job.id] = self._load(job.id)
        return state

    def _load(self, job_id: str) -> _State:
        """İlk erişimde diskten okur; eksik ya da bozuk sonuç yok sayılır."""
        state = _State()
        try:
            raw = json.loads(self._record(job_id).read_text("utf-8"))
            if raw["running"]:
                state.error = INTERRUPTED
            if raw["folder"] is not None:
                summary = NotesSummary.model_validate(raw["summary"])
                folder = self._folder(job_id) / Path(raw["folder"]).name
                if all((folder / f.name).is_file() for f in summary.files):
                    state.folder, state.summary = folder.name, summary
        except FileNotFoundError:
            return state
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Nota kaydı okunamadı, yok sayıldı: %s (%s)", job_id, exc)
        self._clean(job_id, state)
        return state

    def _describe(self, state: _State) -> NotesOut:
        run = state.run
        if run is not None:
            message, progress = "Sırada bekliyor", 0.0
            if run.started is not None:
                message, progress = run.download or _STAGES[run.stage][0], self._progress(run)
            return NotesOut(
                state="running", progress=progress, message=message, summary=state.summary
            )
        return NotesOut(
            state="error" if state.error else "ready" if state.summary else "idle",
            progress=1.0 if state.summary and not state.error else 0.0,
            message=state.error or "",
            summary=state.summary,
        )

    def _progress(self, run: _Run) -> float:
        stages = run.stages
        share = _STAGES[run.stage][1]
        inner = run.fraction
        if inner is None:
            expected = max(0.1, run.job.source.duration * self._pace * share)
            inner = (time.monotonic() - run.stage_started) / expected
        names = list(_STAGES)
        before = sum(
            _STAGES[name][1] for name in stages if names.index(name) < names.index(run.stage)
        )
        total = sum(_STAGES[name][1] for name in stages)
        return min((before + share * min(inner, 0.98)) / total, 0.99)

    def _drop(self, state: _State) -> None:
        if state.run is not None:
            state.run.cancel.set()
            if state.run in self._queue:
                self._queue.remove(state.run)
            state.run = None

    # -- üretim -----------------------------------------------------------------------
    def _pump(self) -> None:
        """Kilit altında çağrılır; boştaysa sıradaki şarkıyı başlatır."""
        if self._active is None and self._queue and not self._stopping:
            run = self._active = self._queue.popleft()
            run.started = run.stage_started = time.monotonic()
            threading.Thread(
                target=self._work, args=(run,), name="stemlab-notes", daemon=True
            ).start()

    def _work(self, run: _Run) -> None:
        workdir: Path | None = None
        error: BaseException | None = None
        try:
            # İş silinirse klasörü yeniden oluşmasın diye çıktı iş klasörünün dışında üretilir.
            workdir = self._storage.new_tmp("notes")
            result, dropped = self._transcribe(run, workdir / "out")
            self._publish(run, workdir / "out", result, dropped)
        except JobCancelled:
            pass
        except BaseException as exc:  # noqa: BLE001 - iş parçacığında kaybolmasın
            error = exc
        message = None
        if error is not None and not run.cancel.is_set():
            log.error("Nota çıkarılamadı: %s", run.job.id, exc_info=error)
            message = self._explain(error)  # geçici dosyalar silinmeden: dolu disk boşalmasın
        if workdir is not None:
            self._storage.janitor.discard(workdir)
        with self._lock:
            self._active = None
            state = self._states.get(run.job.id)
            if state is not None and state.run is run and message is not None:
                state.run, state.error = None, message
                with contextlib.suppress(OSError):
                    self._save(run.job.id, state)
            self._idle.notify_all()
            self._pump()

    def _transcribe(self, run: _Run, out_dir: Path) -> tuple[Transcription, bool]:
        song = safe_base_name(run.job.filename)

        def report(message: str, fraction: float | None = None) -> None:
            if run.cancel.is_set():
                raise JobCancelled
            text = message.removeprefix(f"{song}: ")
            words, now = text.replace(",", " ").split(), time.monotonic()
            with self._lock:
                run.download = f"M{text[1:]}" if text.startswith(_DOWNLOADING) else ""
                if run.download:
                    return
                if words and words[0] in _STAGES and words[0] != run.stage:
                    run.stage, run.stage_started = words[0], now
                    if run.stage in POLYPHONIC and run.quick_seconds is None:
                        run.quick_seconds = now - run.started
                run.fraction = (fraction or 0.0) if run.stage in POLYPHONIC else fraction

        stems = {
            s.name: self._storage.stem_path(run.job.id, s.name)
            for s in run.job.stems
            if s.name in _KNOWN
        }
        report("")
        with self._lock:
            folder = self._state(run.job).folder
        before = folder and self._saved(self._folder(run.job.id) / folder / _SAVED)
        if before and run.options.reuse and before.version == __version__:
            run.before = before
        result = transcribe_stems(
            song, stems, out_dir, progress=report, guitar=run.options.guitar,
            piano=run.options.piano, threads=self._threads, cancel=run.cancel,
            overrides=_overrides(run.options.overrides), known=run.known,
        )  # fmt: skip
        return self._with_edits(run, result, before or None, song, out_dir)

    def _with_edits(
        self, run: _Run, result: Transcription, before: saved.Saved | None, song: str, out_dir: Path
    ) -> tuple[Transcription, bool]:
        """Önceki sonuçta elle düzeltilmiş akorları vuruşlar aynı kaldıysa taşır, sonucu saklar.

        İkinci değer: düzeltmeler vardı ama bırakıldı."""
        found, dropped = result.chords, False
        if before is not None and any(chord.edited for chord in before.result.chords):
            dropped = not (found and _same_beats(before.result.info, result.info))
            if not dropped:
                chords = keep_edits(found, before.result.chords, result.info)
                for path in result.files:
                    path.unlink()
                result = rewrite(result, song, out_dir, chords)
        raw = {**run.known, **result.raw}
        saved.save(out_dir / _SAVED, saved.Saved(result, found, song), raw)
        return result, dropped

    def _threads(self) -> int:
        return max(1, (os.cpu_count() or 1) // 4) if self._separating() else default_threads()

    def _publish(self, run: _Run, out_dir: Path, result: Transcription, dropped: bool) -> None:
        summary = _summarize(result, out_dir)
        summary.edits_dropped = dropped
        with self._lock:  # iptal ile sonucun görünür olması birbirini dışlar
            if run.cancel.is_set():
                raise JobCancelled
            state = self._states[run.job.id]
            self._replace(run.job.id, out_dir, summary)
            state.run = None
            timed = run.started is not None and not run.known
            if timed and run.job.source.duration > 20:
                spent = run.quick_seconds or time.monotonic() - run.started
                pace = spent / run.job.source.duration
                self._pace += 0.5 * (pace - self._pace)

    def _explain(self, error: BaseException) -> str:
        if disk_is_full(error, self._storage.root):
            return "Diskte yer kalmadığı için notalar yazılamadı."
        return f"Nota çıkarılamadı: {str(error).strip() or type(error).__name__}"

    # -- kayıt ------------------------------------------------------------------------
    def _record(self, job_id: str) -> Path:
        return self._storage.job_dir(job_id) / "notes.json"

    def _folder(self, job_id: str) -> Path:
        return self._storage.job_dir(job_id) / "notes"

    def _save(self, job_id: str, state: _State, running: bool = False) -> None:
        path = self._record(job_id)
        record = {
            "running": running,
            "folder": state.folder,
            "summary": state.summary and state.summary.model_dump(),
        }
        partial = path.with_name(f"{path.name}.tmp")
        with open(partial, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        fsutil.replace(partial, path)

    def _clean(self, job_id: str, state: _State) -> None:
        """Geçerli olmayan sonuç klasörlerini siler."""
        with contextlib.suppress(OSError):
            for path in list(self._folder(job_id).iterdir()):
                if path.name != state.folder:
                    self._storage.janitor.discard(path)


def _text_kind(label: str) -> str:
    return "tab" if label.endswith(" tab") else "chords" if label == "akorlar" else "info"


def _overrides(given: NotesOverrides) -> Overrides:
    key = given.key and (given.key.tonic, given.key.mode)
    return Overrides(given.tempo, given.beats_per_bar, given.bar_shift, key)


def _same_beats(old: SongInfo, new: SongInfo) -> bool:
    """Tempo ve ölçü aynı mı; ölçü başının kayması akorların vuruşlardaki yerini değiştirmez."""
    return (
        old.beats_per_bar == new.beats_per_bar
        and len(old.beats) == len(new.beats)
        and all(abs(a - b) < 0.01 for a, b in zip(old.beats, new.beats, strict=True))
    )


def _summarize(result: Transcription, folder: Path) -> NotesSummary:
    """Dosyaları da pencereye uydurur: komut satırı seçeneğinin yerine ayarın adı yazılır."""
    for path in result.files:
        if path.name.endswith(" - bilgi.txt"):
            text = path.read_text("utf-8")
            path.write_text(text.replace(_CLI_HINT, _UI_HINT), encoding="utf-8")
    info, given, detected = result.info, result.overrides, result.detected
    parts = [*PARTS, *(p for p in POLYPHONIC if result.notes.get(p))]
    files = []
    for path in result.files:
        label = path.stem.rpartition(" - ")[2]
        kind = {".mid": "midi", ".musicxml": "musicxml"}.get(path.suffix)
        files.append(
            NoteFileOut(
                name=path.name,
                part=next((p for p in parts if label.split()[0] == p), None),
                kind=kind or _text_kind(label),
                bytes=path.stat().st_size,
            )
        )
    other = info.tempo_alternative
    return NotesSummary(
        key=KeyOut(name=info.key, score=finite(info.key_score)),
        key_confidence=finite(info.key_confidence),
        alternatives=[KeyOut(name=k.name, score=finite(k.score)) for k in info.alternatives],
        tempo=finite(info.tempo, 1000),
        tempo_alternative=None if other is None else finite(other, 1000),
        tempo_steady=info.steady,
        meter=f"{info.beats_per_bar}/4",
        meter_is_guess=info.meter_is_guess,
        measure_starts=[round(s, 3) for s in info.measure_starts],
        pickup_beats=info.downbeat,
        chords=[_chord(chord, info) for chord in result.chords],
        tuning_hz=finite(info.reference_hz, 1000),
        tuning_cents=finite(info.tuning_cents),
        overrides=NotesOverrides(
            tempo=given.tempo,
            beats_per_bar=given.beats_per_bar,
            bar_shift=given.bar_shift,
            key=given.key and NotesKey(tonic=given.key[0], mode=given.key[1]),
        ),
        detected=detected
        and DetectedOut(
            key=detected.key,
            tempo=finite(detected.tempo, 1000),
            meter=f"{detected.beats_per_bar}/4",
        ),
        correctable=bool(result.chords) and (folder / _SAVED).is_file(),
        parts=[NotePartOut(name=p, count=len(result.notes.get(p, ()))) for p in parts],
        warnings=[w.replace(_CLI_HINT, _UI_HINT) for w in result.warnings],
        files=files,
    )


def _chord(chord: Chord, info: SongInfo) -> ChordOut:
    simple = chord.simple()
    return ChordOut(
        start=round(chord.start, 3),
        end=round(chord.end, 3),
        measure=chord.measure,
        beat=chord.beat_in_measure,
        beats=chord.beats,
        name_tr=chord.name(info),
        name_en=chord.name(info, "en"),
        degree=chord.degree(info),
        simple_tr=simple.name(info),
        simple_en=simple.name(info, "en"),
        simple_degree=simple.degree(info),
        confidence=round(finite(chord.confidence), 2),
        detail_confidence=round(finite(chord.detail_confidence), 2),
        sure=chord.sure,
        root=chord.root,
        quality=chord.quality,
        bass=chord.bass,
        edited=chord.edited,
    )
