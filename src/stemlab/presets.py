"""Ön ayarlar: hangi modelin hangi giriş üzerinde, hangi örtüşmeyle çalışacağı."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import MODELS
from .types import MAIN_STEMS, PresetInfo


@dataclass(frozen=True)
class Pass:
    """Tek bir model geçişi."""

    model: str  # models.MODELS anahtarı
    overlap: int = 2  # her örneği kapsayan parça sayısı; yüksek = yavaş, daha pürüzsüz
    source: str = "mix"  # "mix" ya da "instrumental" (miks − o ana dek bulunan vokal)
    # Bu geçişten alınacak kanallar ve ağırlıkları. Aynı kanal birden çok geçişten
    # alınırsa ağırlıklı ortalaması kullanılır. "other" hiçbir zaman alınmaz: artıktır.
    take: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    description: str
    passes: tuple[Pass, ...]
    relative_speed: float

    def info(self) -> PresetInfo:
        models = [MODELS[p.model].filename for p in self.passes]
        return PresetInfo(
            id=self.id,
            label=self.label,
            description=self.description,
            stems=MAIN_STEMS,
            models=tuple(dict.fromkeys(models)),
            supports_drum_split=True,
            supports_vocal_split=True,
            relative_speed=self.relative_speed,
        )


_ALL = {name: 1.0 for name in MAIN_STEMS if name != "other"}

_INSTRUMENTS = {name: 1.0 for name in _ALL if name != "vocals"}

PRESETS: dict[str, Preset] = {
    "fast": Preset(
        id="fast",
        label="Hızlı",
        description="Kısa sürede önizleme kalitesi; kanallar arası sızıntı daha belirgindir.",
        passes=(Pass("htdemucs_6s", take=_ALL),),
        relative_speed=0.4,
    ),
    "balanced": Preset(
        id="balanced",
        label="Dengeli",
        description="Altı kanalı tek geçişte yüksek kalitede ayırır.",
        passes=(Pass("bs_roformer_sw", take=_ALL),),
        relative_speed=3.5,
    ),
    # Ölçüm (4 gerçek parça, scripts/benchmark.py): tek geçişe göre kanal başına ortalama
    # +0,1–0,3 dB. Yalnızca vokalsiz mikse bakan geçiş bazı parçalarda davul ve bası
    # 0,4 dB bozdu; iki geçişin ortalaması bu kaybı gideriyor. Örtüşmeyi 4'e çıkarmak
    # ölçülebilir bir kazanç sağlamadı.
    "studio": Preset(
        id="studio",
        label="Stüdyo",
        description=(
            "Ek vokal modeli ve vokalsiz miks üzerinde ikinci geçişle en temiz sonuç; "
            "Dengeli ayara göre yaklaşık üç kat sürer."
        ),
        passes=(
            Pass("bs_roformer_sw", take=_ALL),
            Pass("vocals", take={"vocals": 1.0}),
            Pass("bs_roformer_sw", source="instrumental", take=_INSTRUMENTS),
        ),
        relative_speed=10.0,
    ),
}

# Alt ayırma geçişleri; giriş üst kanaldır.
DRUM_SPLIT = Pass("drumsep")
VOCAL_SPLIT = Pass("karaoke")
