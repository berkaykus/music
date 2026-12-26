"""Ön ayarlar: hangi modelin hangi giriş üzerinde, hangi örtüşmeyle çalışacağı."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import MODELS
from .types import (
    MAIN_STEMS,
    VOCAL_SUBSTEMS,
    PresetInfo,
)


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
            supports_other_split=True,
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
    # Ölçüm: vokal tek geçişe göre +0,9 dB (10 gerçek parça); öbür kanallar ikinci geçişle
    # ortalama +0,1–0,3 dB (4 parça, önceki vokal modeliyle, scripts/benchmark.py). Yalnızca
    # vokalsiz mikse bakan geçiş bazı parçalarda davul ve bası 0,4 dB bozdu; iki geçişin
    # ortalaması bu kaybı gideriyor. Örtüşmeyi 4'e çıkarmak ölçülebilir bir kazanç sağlamadı.
    "studio": Preset(
        id="studio",
        label="Stüdyo",
        description=(
            "Ek vokal modeli ve vokalsiz miks üzerinde ikinci geçişle en temiz sonuç; "
            "Dengeli ayara göre yaklaşık dört kat sürer."
        ),
        passes=(
            Pass("bs_roformer_sw", take=_ALL),
            Pass("vocals", take={"vocals": 2.0}),  # tek başına da daha iyi; 2:1 ortalama en iyisi
            Pass("bs_roformer_sw", source="instrumental", take=_INSTRUMENTS),
        ),
        relative_speed=15.0,
    ),
}


@dataclass(frozen=True)
class Split:
    """Bir üst kanalın alt kanallara bölünmesi; modelin girişi üst kanaldır."""

    parent: str
    names: tuple[str, ...]  # sonuncusu artıktır: üst kanal − öbür alt kanallar
    step: Pass
    option: str  # bu bölmeyi açan SeparationOptions alanı
    stage: str
    message: str
    # Alt kanalın var sayılması için toplam 2 sn boyunca ulaşması gereken düzey (dB; miksin en
    # yüksek 0,4 sn'lik bölümüne göre). Burada adı olan kanal eşiğin altındaysa hiç üretilmez.
    presence: dict[str, float] = field(default_factory=dict)
    # Otomatik kipte artık kanalın bundan kısık çıkması, üst kanalın bölünecek bir yanı olmadığı
    # anlamına gelir (ör. geri vokal yok); o zaman hiç alt kanal üretilmez.
    remainder_presence: float | None = None
    # Modelin çıkışları örtüşüyorsa zaman-frekans hücreleri aralarında paylaştırılır.
    shared: bool = False


SPLITS: tuple[Split, ...] = (
    Split(
        "drums", ("kick", "snare", "toms", "hihat", "cymbals"), Pass("drumsep"),
        "split_drums", "split_drums", "Davul parçaları ayrılıyor…",
    ),
    Split(
        "vocals", VOCAL_SUBSTEMS, Pass("karaoke"),
        "split_vocals", "split_vocals", "Ana ve geri vokal ayrılıyor…",
        # Ölçümde geri vokali olmayan kesitlerde kalan, vokalin 33–52 dB altında.
        remainder_presence=-35.0,
    ),
    Split(
        "other", ("wind", "strings", "organ", "other_rest"), Pass("instruments"),
        "split_other", "split_other", "Üflemeliler ve yaylılar ayrılıyor…",
        # Ölçümde var olan enstrümanlar -23 dB'in üstünde, bulunmayanların
        # çoğu -36 dB'in altında; aradakiler, enstrümana benzeyen synth ve akordeon sesleriydi.
        presence={"wind": -28.0, "strings": -28.0, "organ": -28.0},
        shared=True,
    ),
)  # fmt: skip
