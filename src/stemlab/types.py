"""Motor ile sunucu arasındaki sabit arayüz.

Bu dosya motorun (ayırma + dışa aktarma) dış dünyaya verdiği veri tiplerini ve
işlev imzalarını tanımlar. Sunucu yalnızca bu tiplere ve ``stemlab.engine``
modülündeki işlevlere dayanır; motorun iç yapısını bilmez.

Ayrıntılı açıklama: docs/ARCHITECTURE.md
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

# Ana kanallar (sabit sıra). "other", toplamı özgün miksle eşitleyen artık kanaldır.
MAIN_STEMS: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
# İsteğe bağlı alt kanallar. Her bölmede son alt kanal artıktır: alt kanalların toplamı üst
# kanala eşittir. Motor, şarkıda bulunmayan enstrümanın alt kanalını hiç üretmeyebilir; o
# durumda sesi artık alt kanalda kalır.
DRUM_SUBSTEMS: tuple[str, ...] = ("kick", "snare", "toms", "hihat", "ride", "crash")
VOCAL_SUBSTEMS: tuple[str, ...] = ("lead_vocals", "backing_vocals")
# "Diğer" kanalından çıkarılabilen enstrümanlar; "other_rest" geriye kalandır. Şimdiki motor
# davulda ride ve crash yerine "cymbals", "diğer"de "keys" dışındakileri üretir; öbür adlar
# eski işler ve ileride eklenebilecek modeller için tanımlı kalır.
OTHER_SUBSTEMS: tuple[str, ...] = ("wind", "strings", "organ", "keys", "other_rest")
# Motorun üretebileceği bütün alt kanal adları ve üst kanalları. Arayüz ve sunucu bu
# listedeki her ada hazır olmalıdır; motor sürümüne göre yalnızca bir bölümü üretilir.
SUBSTEM_PARENTS: dict[str, str] = {
    **dict.fromkeys(DRUM_SUBSTEMS, "drums"),
    "cymbals": "drums",  # ride + crash ayrılmadığında
    **dict.fromkeys(VOCAL_SUBSTEMS, "vocals"),
    **dict.fromkeys(OTHER_SUBSTEMS, "other"),
    "acoustic_guitar": "guitar",
    "electric_guitar": "guitar",
    "sax": "wind",
    "brass": "wind",
    "wind_rest": "wind",
}

PresetId = Literal["fast", "balanced", "studio"]
ExportFormat = Literal["wav", "flac", "aiff", "mp3", "m4a", "ogg"]
ExportLayout = Literal["separate", "multichannel", "mixdown"]
BitDepth = Literal["16", "24", "32f"]


@dataclass(frozen=True)
class AudioInfo:
    """Kaynak dosyanın özellikleri (ffprobe ile okunur)."""

    duration: float  # saniye
    sample_rate: int  # Hz
    channels: int  # 1 = mono, 2 = stereo
    codec: str  # ör. "mp3", "flac", "pcm_s16le"
    bit_depth: int | None  # kayıpsız kaynaklarda örnek derinliği, yoksa None
    title: str | None = None
    artist: str | None = None


@dataclass(frozen=True)
class PresetInfo:
    id: str  # PresetId
    label: str  # Türkçe kısa ad, ör. "Stüdyo"
    description: str  # Türkçe bir cümle
    stems: tuple[str, ...]  # bu ayarın ürettiği ana kanallar
    models: tuple[str, ...]  # kullanılan model dosya adları
    supports_drum_split: bool
    supports_vocal_split: bool
    relative_speed: float  # CPU'da kabaca "işlem süresi / şarkı süresi"
    supports_other_split: bool = False


@dataclass
class SeparationOptions:
    preset: str = "balanced"  # PresetId
    split_drums: bool = False  # davulu kick/snare/toms/hihat/ziller olarak da ayır
    split_vocals: bool = False  # vokali ana vokal / geri vokal olarak da ayır
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"
    split_other: bool = False  # "diğer" kanalından üflemeli, yaylı ve org çıkar
    # True ise üç ``split_*`` seçeneği yok sayılır: ana ayırmadan sonra dolu çıkan her üst
    # kanal kendiliğinden bölünür, boş kanal için ek model geçişi yapılmaz.
    # Vokal ve diğer kanalı için bölmeye motor karar verir; davul yine split_drums ile istenir.
    auto_split: bool = False


@dataclass(frozen=True)
class ProgressEvent:
    fraction: float  # 0.0 – 1.0, tüm işin ilerlemesi (monoton artar)
    stage: (
        # makine kimliği: "decode" | "separate" | "split_drums" | "split_vocals" |
        # "split_other" | "finalize"
        str
    )
    message: str  # kullanıcıya gösterilecek Türkçe metin


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class StemFile:
    """Diske yazılmış tek bir kanal.

    Dosya her zaman 32 bit kayan noktalı WAV'dır; örnek hızı, kanal sayısı ve
    örnek sayısı kaynak dosyayla birebir aynıdır (kanallar örnek hassasiyetinde
    hizalıdır).
    """

    name: str  # MAIN_STEMS ya da SUBSTEM_PARENTS anahtarlarından
    path: Path
    parent: str | None  # alt kanal ise üst kanalın adı (SUBSTEM_PARENTS), değilse None
    peak: float  # doğrusal tepe değeri (0..1+)
    rms_db: float  # dBFS; sessiz kanalda -120.0
    silent: bool  # kanal pratikte boşsa True (ör. şarkıda piyano yok)


@dataclass
class SeparationResult:
    source: AudioInfo
    stems: list[StemFile]
    preset: str
    models: list[str]
    device: str  # gerçekte kullanılan aygıt
    elapsed_seconds: float
    # Ana kanalların toplamı ile özgün miks arasındaki fark (dBFS, tepe). Artık kanal
    # sayesinde -100 dB'in altında olmalıdır.
    reconstruction_error_db: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExportOptions:
    format: str = "wav"  # ExportFormat
    bit_depth: str = "24"  # BitDepth; yalnızca wav/flac/aiff için (flac 32f desteklemez → 24)
    sample_rate: int | None = None  # None = kaynak örnek hızı
    bitrate_kbps: int = 320  # mp3/m4a/ogg için
    layout: str = "separate"  # ExportLayout
    # Kanal başına kazanç (dB). Yalnızca layout="mixdown" için uygulanır; diğer
    # düzenlerde kanallar değiştirilmeden yazılır.
    gains_db: dict[str, float] = field(default_factory=dict)
    dither: bool = True  # 16 bit'e inerken TPDF dither
    base_name: str = "track"  # dosya adlarının ön eki (ör. şarkı adı)


class JobCancelled(Exception):
    """İptal istendiğinde motor tarafından fırlatılır."""


class Engine(Protocol):
    """Motorun sunucuya verdiği arayüz. ``stemlab.engine`` modülü bunu sağlar."""

    def probe(self, path: Path) -> AudioInfo: ...

    def list_presets(self) -> list[PresetInfo]: ...

    def device_info(self) -> dict[str, str]:
        """Ör. {"device": "cuda", "name": "NVIDIA RTX 4070", "backend": "audio-separator"}"""
        ...

    def separate(
        self,
        input_path: Path,
        out_dir: Path,
        options: SeparationOptions,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> SeparationResult:
        """Kaynağı ayırır, kanalları ``out_dir/<ad>.wav`` olarak yazar."""
        ...

    def export(
        self,
        stems: list[StemFile],
        out_dir: Path,
        options: ExportOptions,
    ) -> list[Path]:
        """Seçilen kanalları istenen biçimde yazar ve oluşan dosyaları döndürür.

        - separate: kanal başına bir dosya → ``<base_name> - <kanal>.<uzantı>``
        - multichannel: tek dosya, her kanal ardışık kanal çifti (yalnızca wav/flac)
        - mixdown: ``gains_db`` uygulanmış tek stereo dosya
        """
        ...

    def peaks(self, path: Path, points: int) -> list[float]:
        """Dalga biçimi çizimi için ``points`` adet 0..1 arası tepe değeri."""
        ...


class DesktopBridge(Protocol):
    """Masaüstü penceresinin sunucuya verdiği arayüz (yalnızca masaüstü uygulamasında).

    Sunucu, klasöre dışa aktarma ve klasör açma uç noktalarını yalnızca bir köprü
    verildiğinde etkinleştirir.
    """

    @property
    def available(self) -> bool:
        """Yerel pencere kullanılabilir mi. False ise arayüz tarayıcı indirmesine döner."""
        ...

    def pick_folder(self, initial: Path | None = None) -> Path | None:
        """Yerel klasör seçme penceresini açar; kullanıcı vazgeçerse None döndürür."""
        ...

    def open_folder(self, path: Path) -> None:
        """Klasörü dosya gezgininde açar."""
        ...
