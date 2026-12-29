"""Kullanılan ayırma ve nota modelleri, özellikleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import MAIN_STEMS


@dataclass(frozen=True)
class ModelFile:
    """audio-separator listesinde olmayan model dosyası."""

    name: str  # model klasöründeki ad
    url: str
    size: int  # bayt
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    filename: str  # audio-separator model adı; ``files`` doluysa yalnızca gösterilen ad
    stems: tuple[str, ...]  # stemlab adlarıyla ürettiği kanallar
    cost: float  # CPU'da kabaca işlem/ses süresi (overlap=2); ilerleme payı için
    renames: dict[str, str] = field(default_factory=dict)
    # Aşağıdakiler yalnızca ``backends/direct.py`` ile yüklenen modeller içindir. Birden çok
    # dosya varsa ``stems`` ile aynı sıradadır: gövdeleri aynıdır, çıkış katmanları farklıdır.
    files: tuple[ModelFile, ...] = ()
    kind: str = "bs_roformer"  # ya da "mdx23c"
    network: dict[str, Any] = field(default_factory=dict)  # ağın yapılandırması
    chunk: int = 0  # tek seferde işlenen örnek sayısı


def _mega(stem: str, size: int, sha256: str) -> ModelFile:
    name = f"bs_mega_53stem_{stem}_mvsep.ckpt"
    base = "https://huggingface.co/noblebarkrr/BS-Roformer-MVSep-Mega-53-stems/resolve/main/v1/"
    return ModelFile(name, base + name, size, sha256)


_MEGA_NETWORK = {
    "dim": 256,
    "depth": 12,
    "stereo": True,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "mask_estimator_depth": 2,
    "mlp_expansion_factor": 2,
    "stft_hop_length": 512,
}

MODELS: dict[str, ModelSpec] = {
    "htdemucs_6s": ModelSpec("htdemucs_6s.yaml", MAIN_STEMS, 0.4),
    "bs_roformer_sw": ModelSpec("BS-Roformer-SW.ckpt", MAIN_STEMS, 3.4),
    # Önceki ek vokal modeline göre, SW ile eşit ağırlıklı ortalamada on gerçek parçanın
    # hepsinde daha iyi: ortalama +0,6 dB (15,2 → 15,8). Karşılığında geçişi yaklaşık iki kat sürer.
    "vocals": ModelSpec(
        "bs_leap_xe_voc.ckpt",
        ("vocals",),
        8.6,
        files=(
            ModelFile(
                "bs_leap_xe_voc.ckpt",
                "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/main/Xe/"
                "bs_leap_xe_voc.ckpt",
                267796851,
                "b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d",
            ),
        ),
        network={
            "dim": 256,
            "depth": 16,
            "stereo": True,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "mask_estimator_depth": 2,
            "mlp_expansion_factor": 4,
            "stft_hop_length": 512,
            "freqs_per_bands": (
                *(2,) * 24,
                *(4,) * 36,
                *(12,) * 16,
                *(24,) * 8,
                *(48,) * 4,
                128,
                129,
            ),
        },
        chunk=1722 * 512,
    ),
    # Önceki altı kanallı modele (ride ve crash ayrı) göre ölçülen ortalama kazanç, dB: kick 1,5;
    # trampet 0,6; tom 1,2; hi-hat 1,7; zil 0,6 (10 davul kaydı). Üstelik daha hızlıdır.
    "drumsep": ModelSpec(
        "drumsep_5stems_mdx23c_jarredou.ckpt",
        ("kick", "snare", "toms", "hihat", "cymbals"),
        1.3,
        files=(
            ModelFile(
                "drumsep_5stems_mdx23c_jarredou.ckpt",
                "https://huggingface.co/xavriley/source_separation_mirror/resolve/main/"
                "drumsep_5stems_mdx23c_jarredou.ckpt",
                437648758,
                "1f8e636fb674b88a52c8399fde9a4ebe2b72b065ca07eed4e03ab1c9f0bfb2e0",
            ),
        ),
        kind="mdx23c",
        network={
            "audio": {"dim_f": 1024, "hop_length": 512, "n_fft": 2048, "num_channels": 2},
            "model": {
                "act": "gelu",
                "bottleneck_factor": 4,
                "growth": 128,
                "norm": "InstanceNorm",
                "num_blocks_per_scale": 2,
                "num_channels": 128,
                "num_scales": 5,
                "num_subbands": 4,
                "scale": [2, 2],
            },
            "training": {
                "target_instrument": None,
                "instruments": ["kick", "snare", "toms", "hihat", "cymbals"],
            },
        },
        chunk=1023 * 512,
    ),
    "karaoke": ModelSpec(
        "bs_roformer_karaoke_frazer_becruily.ckpt",
        ("lead_vocals",),
        3.5,
        renames={"vocals": "lead_vocals"},
    ),
    # MVSep Mega 53: 53 enstrümanlık ortak gövde; yalnızca gereken çıkışların dosyaları iner.
    # Ölçüm (gerçek çok kanallı kayıtlar, girdi "diğer" kanalı): modelin genel "strings" çıkışı
    # synth sesini de yaylı sayıyor; "bowed_strings" gerçek yaylıda ona yakın sonuç verip bu
    # yanılgıların çoğunu yapmıyor. "keys" çıkışı kullanılmıyor: elektrikli piyano ana ayırmada
    # zaten piyano kanalına gidiyor, "diğer" kanalında ise bu çıkış orgu ikinci kez veriyor.
    "instruments": ModelSpec(
        "bs_mega_53stem_mvsep_v1",
        ("wind", "strings", "organ"),
        2.8,
        files=(
            _mega(
                "wind", 77616219, "c2ae2f8b7aa777dba3596fa8a8c0aec42b1bf3c493ebdc9aaf2daeffcab9d025"
            ),
            _mega(
                "bowed_strings",
                77622628,
                "598a644d78dd6a385140b2134733eef42d9525805a84d55f224c80a1ca39ff61",
            ),
            _mega(
                "organ",
                77616988,
                "14c1c2a26fbd5061be85a31a170b6989ba296871895905ea6a1a048d200895ba",
            ),
        ),
        network=_MEGA_NETWORK,
        chunk=1723 * 512,  # yayımlanan 882000'e en yakın STFT adımı katı
    ),
}

_NOTES = (
    "https://huggingface.co/xavriley/midi-transcription-models/resolve/"
    "b7bec65a2b860aca72856b0feef58b5df407b777/"
)
# Nota çıkarma ağları (``transcribe/crnn.py``). Ölçülen nota başlangıcı F1'i, ayrılmış kanalda:
# gitar 0,90, piyano 0,92.
NOTE_MODELS: dict[str, ModelFile] = {
    "gitar": ModelFile(
        "guitar-fl.pth",
        _NOTES + "guitar-fl.pth",
        98916957,
        "50d93dba89bdd3401849bc735614478e83d9f46d21fa3f71d8aca5acc0a52028",
    ),
    "piyano": ModelFile(
        "piano_kroma.safetensors",
        _NOTES + "piano_kroma.safetensors",
        49360574,
        "a7fe08f27c6257faad8ceb95eb212832826abcb975ee48aafb1590775f974a43",
    ),
}

# Akor ağı (``transcribe/chordnet.py``): Jiang ve ark., ISMIR 2019; özgün kod ve ağırlıklar MIT
# lisanslıdır. Bu dosya üçüncü bir kişinin ONNX'e çevirdiği hâlidir, o da MIT olarak yayımlıyor.
CHORD_MODEL = ModelFile(
    "chords_lvc.onnx",
    "https://huggingface.co/d0d0d9/prisjam-models/resolve/"
    "14b8f423144594e62d1a6c422321a8775f1b3db1/chords_lvc.onnx",
    9449912,
    "71f178e0e51aca5dd0771a4f3be31db7ccea81b8916b572b5e906b7540184112",
)
