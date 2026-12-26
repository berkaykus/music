"""Kullanılan ayırma modelleri ve özellikleri."""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import DRUM_SUBSTEMS, MAIN_STEMS


@dataclass(frozen=True)
class ModelSpec:
    filename: str  # audio-separator model adı
    stems: tuple[str, ...]  # stemlab adlarıyla ürettiği kanallar
    cost: float  # CPU'da kabaca işlem/ses süresi (overlap=2); ilerleme payı için
    # Yayımlanan yapılandırmadaki STFT adımı eğitimdekiyle uyuşmuyorsa doğru değer.
    stft_hop: int | None = None
    renames: dict[str, str] = field(default_factory=dict)


MODELS: dict[str, ModelSpec] = {
    "htdemucs_6s": ModelSpec("htdemucs_6s.yaml", MAIN_STEMS, 0.4),
    "bs_roformer_sw": ModelSpec("BS-Roformer-SW.ckpt", MAIN_STEMS, 3.4),
    "vocals": ModelSpec(
        "bs_roformer_vocals_resurrection_unwa.ckpt",
        ("vocals",),
        4.0,
        # Yapılandırma dosyası 441 yazıyor, ancak parça boyu (785920 = 1535 × 512) 512'ye
        # uyuyor. Ölçüm de bunu doğruladı: aynı parçada vokal SDR 8,3 dB yerine 14,6 dB.
        stft_hop=512,
    ),
    "drumsep": ModelSpec("MDX23C-DrumSep-aufr33-jarredou.ckpt", DRUM_SUBSTEMS, 1.5),
    "karaoke": ModelSpec(
        "bs_roformer_karaoke_frazer_becruily.ckpt",
        ("lead_vocals",),
        3.5,
        renames={"vocals": "lead_vocals"},
    ),
}
