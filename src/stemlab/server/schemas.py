"""HTTP API veri modelleri (docs/ARCHITECTURE.md, "Sunucu (HTTP API)")."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from stemlab.types import BitDepth, ExportFormat, ExportLayout

JobStatus = Literal["queued", "running", "done", "error", "cancelled"]
TERMINAL: frozenset[str] = frozenset({"done", "error", "cancelled"})

STEM_LABELS: dict[str, str] = {
    "vocals": "Vokal",
    "drums": "Davul",
    "bass": "Bas",
    "guitar": "Gitar",
    "piano": "Piyano",
    "other": "Diğer",
    "kick": "Kick",
    "snare": "Trampet",
    "toms": "Tomlar",
    "hihat": "Hi-hat",
    "ride": "Ride",
    "crash": "Crash",
    "lead_vocals": "Ana vokal",
    "backing_vocals": "Geri vokal",
    "cymbals": "Ziller",
    "wind": "Üflemeliler",
    "strings": "Yaylılar",
    "organ": "Org",
    "keys": "Klavye / synth",
    "other_rest": "Diğer (kalan)",
    "acoustic_guitar": "Akustik gitar",
    "electric_guitar": "Elektro gitar",
    "sax": "Saksafon",
    "brass": "Bakır üflemeliler",
    "wind_rest": "Üflemeliler (kalan)",
}

# Koyu zeminde okunan, birbirinden ayırt edilebilen sabit renkler.
STEM_COLORS: dict[str, str] = {
    "vocals": "#e879f9",
    "drums": "#fb923c",
    "bass": "#60a5fa",
    "guitar": "#4ade80",
    "piano": "#facc15",
    "other": "#94a3b8",
    "kick": "#f87171",
    "snare": "#fdba74",
    "toms": "#d97706",
    "hihat": "#fde68a",
    "ride": "#a3e635",
    "crash": "#2dd4bf",
    "lead_vocals": "#f472b6",
    "backing_vocals": "#a78bfa",
    "cymbals": "#bef264",
    "wind": "#22d3ee",
    "strings": "#fb7185",
    "organ": "#818cf8",
    "keys": "#c084fc",
    "other_rest": "#7c8ba1",
    "acoustic_guitar": "#86efac",
    "electric_guitar": "#10b981",
    "sax": "#f59e0b",
    "brass": "#fef08a",
    "wind_rest": "#5fa8b8",
}
FALLBACK_COLOR = "#cbd5e1"


def with_stem_labels(message: str) -> str:
    """Motorun ``vocals: …`` diye başlayan iletisini ``Vokal: …`` yapar."""
    name, separator, rest = message.partition(": ")
    return f"{STEM_LABELS[name]}: {rest}" if separator and name in STEM_LABELS else message


def finite(value: float, limit: float = 300.0) -> float:
    """JSON sonsuz ve NaN taşıyamaz; dB değerlerini sonlu aralığa çeker."""
    value = float(value)
    if math.isnan(value):
        return -limit
    return max(-limit, min(limit, value))


class JobOptions(BaseModel):
    preset: str = "balanced"
    split_drums: bool = False
    split_vocals: bool = False
    split_other: bool = False
    # Bu alan eklenmeden önce kaydedilmiş işler otomatik bölünmemişti; yeni işlerin
    # varsayılanını ``for_new_job`` belirler.
    auto_split: bool = False

    @classmethod
    def for_new_job(cls, raw: str | None) -> JobOptions:
        """İstemcinin gönderdiği seçenekler. Bölmeyle ilgili hiçbir alan yoksa bölme
        otomatiktir; yalnızca ``split_*`` gönderen istemcinin seçimi olduğu gibi uygulanır."""
        options = cls.model_validate_json(raw) if raw else cls()
        if options.model_fields_set.isdisjoint(
            {"auto_split", "split_drums", "split_vocals", "split_other"}
        ):
            options.auto_split = True
        return options


class SourceOut(BaseModel):
    duration: float
    sample_rate: int
    channels: int
    codec: str
    bit_depth: int | None = None


class StemOut(BaseModel):
    name: str
    label: str
    parent: str | None = None
    peak: float
    rms_db: float
    silent: bool
    color: str


class ResultOut(BaseModel):
    device: str
    models: list[str]
    elapsed_seconds: float
    reconstruction_error_db: float
    warnings: list[str] = Field(default_factory=list)


class Job(BaseModel):
    id: str
    filename: str
    title: str
    status: JobStatus = "queued"
    progress: float = 0.0
    stage: str = "decode"
    message: str = ""
    queue_position: int = 0
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    options: JobOptions
    source: SourceOut
    stems: list[StemOut] = Field(default_factory=list)
    result: ResultOut | None = None
    error: str | None = None


class StoredJob(Job):
    """Diskteki kayıt: API alanlarına ek olarak sunucunun iç alanları."""

    source_file: str
    created_ns: int

    def public(self, queue_position: int = 0) -> Job:
        data = self.model_dump(exclude={"source_file", "created_ns"})
        data["queue_position"] = queue_position
        return Job(**data)


class PresetOut(BaseModel):
    id: str
    label: str
    description: str
    stems: list[str]
    models: list[str]
    supports_drum_split: bool
    supports_vocal_split: bool
    supports_other_split: bool = False
    relative_speed: float


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    device: str
    device_name: str
    backend: str
    ready: bool  # aygıt bilgisi belirlendi mi; false iken device geçici olarak "cpu"dur


class PathsOut(BaseModel):
    data: str
    models: str
    logs: str


class DiskOut(BaseModel):
    jobs_bytes: int
    models_bytes: int
    free_bytes: int


class GpuTaskOut(BaseModel):
    state: Literal["idle", "running", "done", "error", "cancelled"] = "idle"
    progress: float = 0.0
    message: str = ""


class GpuPackOut(BaseModel):
    """``gpu_pack.GpuPackStatus`` alanları + ``task``; oraya eklenen alanlar aynen geçer."""

    model_config = ConfigDict(extra="allow")

    supported: bool
    nvidia_detected: bool
    gpu_name: str | None
    installed: bool
    active: bool
    needs_restart: bool
    cuda_unavailable: bool = False
    version: str | None
    download_mb: int
    task: GpuTaskOut


class SystemOut(BaseModel):
    version: str
    desktop: bool
    device: str
    device_name: str
    backend: str
    ready: bool  # aygıt bilgisi belirlendi mi; false iken device geçici olarak "cpu"dur
    paths: PathsOut
    disk: DiskOut
    gpu_pack: GpuPackOut


class PickedFolderOut(BaseModel):
    path: str | None


class OpenFolderRequest(BaseModel):
    which: Literal["data", "models", "logs"] | None = None
    path: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> OpenFolderRequest:
        if (self.which is None) == (self.path is None):
            raise ValueError("'which' ya da 'path' alanlarından yalnızca biri verilmeli")
        return self


class PeaksOut(BaseModel):
    points: int
    peaks: list[float]


def _depth_to_str(value: Any) -> Any:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


BitDepthIn = Annotated[BitDepth, BeforeValidator(_depth_to_str)]
SampleRate = Literal[44100, 48000, 88200, 96000]
GainDb = Annotated[float, Field(ge=-120, le=24, allow_inf_nan=False)]


class ExportRequest(BaseModel):
    stems: list[str] | None = None
    format: ExportFormat = "wav"
    bit_depth: BitDepthIn = "24"
    sample_rate: SampleRate | None = None
    bitrate_kbps: int = Field(320, ge=32, le=512)
    layout: ExportLayout = "separate"
    gains_db: dict[str, GainDb] = Field(default_factory=dict)
    pitch: bool = True  # False: ton değişikliği olmadan


class PitchSettings(BaseModel):
    """Kanal adı → yarım ton (-12..+12, kesirli olabilir). Haritada olmayan kanal değişmez."""

    semitones: dict[str, float] = Field(default_factory=dict)
    preserve_voice: bool = True  # vokal ailesinde ses rengi korunur


class PitchOut(BaseModel):
    state: Literal["idle", "rendering", "error"]
    progress: float
    message: str
    applied: PitchSettings  # çalınan ve dışa aktarılan
    requested: PitchSettings  # son istenen; üretim sürerken ya da yarıda kalınca farklıdır
    versions: dict[str, str]  # sesi değişmiş kanal → adreste kullanılacak sürüm (?v=)


class KeyOut(BaseModel):
    name: str  # "Re minör"
    score: float


NotePart = Literal["bas", "vokal", "davul", "gitar", "piyano"]


class NotePartOut(BaseModel):
    name: NotePart
    count: int  # nota (davulda vuruş) sayısı; 0 = bu bölüm yazılmadı


class NoteFileOut(BaseModel):
    name: str  # indirme adresindeki ad
    part: NotePart | None  # None: şarkının tümü
    kind: Literal["midi", "musicxml", "tab", "chords", "info"]
    bytes: int


class ChordOut(BaseModel):
    """Bir akor. ``simple_*`` yalnız majör, minör ya da 5'li hâlidir; "N": belirgin akor yok."""

    start: float  # saniye
    end: float
    measure: int  # ``measure_starts`` içindeki sıra
    beat: int  # ölçü içinde, 0'dan
    beats: int  # süre; sonraki ölçülere taşabilir
    name_tr: str  # "Lasus4"
    name_en: str  # "Asus4"
    degree: str  # "Vsus4"; sonundaki "*": ton dizisinin dışında
    simple_tr: str
    simple_en: str
    simple_degree: str
    confidence: float  # 0..1, sade adın güveni
    detail_confidence: float  # 0..1, ayrıntılı adın güveni
    sure: bool  # ayrıntı kuşkulu değil
    root: int | None = None  # 0 = Do … 11 = Si; None: akor yok
    quality: str = "N"  # akor türü: "min", "sus4", "maj7" …
    bass: int | None = None  # kökten farklı bas sesi
    edited: bool = False  # elle düzeltildi


class NotesKey(BaseModel):
    tonic: int = Field(ge=0, le=11)  # 0 = Do … 11 = Si
    mode: Literal["major", "minor"]


class NotesOverrides(BaseModel):
    """Elle verilen tempo, ölçü ve ton; boş alanlar kayıttan bulunur."""

    # "half" ve "double", programın bulduğu tempoya göredir
    tempo: Literal["half", "double"] | Annotated[float, Field(ge=20, le=400)] | None = None
    beats_per_bar: Literal[3, 4, 6] | None = None
    bar_shift: int = Field(default=0, ge=-5, le=5)  # ölçü başı kaç vuruş ileri
    key: NotesKey | None = None


class DetectedOut(BaseModel):
    """Programın kendi bulduğu değerler; elle verilmiş olsa da değişmez."""

    key: str
    tempo: float
    meter: str


class NotesSummary(BaseModel):
    key: KeyOut
    key_confidence: float  # 0..1, ikinci adaya göre fark
    alternatives: list[KeyOut]  # iyiden kötüye
    tempo: float  # dakikadaki vuruş
    tempo_alternative: float | None  # yarım ya da iki kat okuma
    tempo_steady: bool
    meter: str  # "4/4"
    meter_is_guess: bool
    # MusicXML'deki ölçülerin başları (saniye); önceki sürümün sonuçlarında boş
    measure_starts: list[float] = []
    pickup_beats: int = 0  # eksik ilk ölçünün vuruşu; 0'dan büyükse ilk ölçü 0 numaradır
    chords: list[ChordOut] = []  # aralıksız; önceki sürümün sonuçlarında boş
    tuning_hz: float  # La4
    tuning_cents: float
    overrides: NotesOverrides = NotesOverrides()
    detected: DetectedOut | None = None  # önceki sürümün sonuçlarında yok
    correctable: bool = False  # akorlar elle düzeltilebilir; önceki sürümün sonuçlarında hayır
    edits_dropped: bool = False  # tempo ya da ölçü değişince elle düzeltilmiş akorlar bırakıldı
    parts: list[NotePartOut]  # gitar ve piyano yalnız yazıldıysa
    warnings: list[str]
    files: list[NoteFileOut]


class NotesOut(BaseModel):
    state: Literal["idle", "running", "ready", "error"]
    progress: float
    message: str
    summary: NotesSummary | None  # hazır sonuç; yeniden çıkarılırken eskisi kalır


class NotesRequest(BaseModel):
    """Kanal yoksa ya da boşsa seçenek etkisizdir. İkisi de ilk kullanımda model indirir."""

    guitar: bool = True
    piano: bool = True
    overrides: NotesOverrides = NotesOverrides()
    # Önceki sonucun notaları tempo ve tondan bağımsızdır; doğruysa sesten yeniden çıkarılmaz.
    reuse: bool = False


class ChordEditIn(BaseModel):
    beats: int = Field(ge=1)
    root: int | None = Field(default=None, ge=0, le=11)  # None: akor yok
    quality: str = "N"
    bass: int | None = Field(default=None, ge=0, le=11)


class ChordsRequest(BaseModel):
    """Şarkının bütün akorları, sırayla; ``None`` programın bulduklarına döner."""

    chords: list[ChordEditIn] | None = Field(max_length=5000)


class NotesFolderRequest(BaseModel):
    folder: str
    files: list[str] | None = None  # None = hepsi


class FolderExportRequest(ExportRequest):
    folder: str


class FolderExportOut(BaseModel):
    folder: str
    files: list[str]
    warnings: list[str]
