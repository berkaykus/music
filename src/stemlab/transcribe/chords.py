"""Akor bulma: vuruşlara bölünmüş kromadan akor adı, bastan kök ve çevrim.

Şarkı, vuruşlarda başlayıp biten parçalara bölünür; her parçanın ortalama kroması akor
kalıplarıyla karşılaştırılır. Toplam uyumu en yüksek, değişimi en az bölünme seçilir
(yarı Markov Viterbi). Parçanın bütünü değerlendirildiği için sesleri sırayla çalınan
(arpej) akor da tek akor olarak okunur.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .chordnet import FRAME_SECONDS, VOCABULARY
from .song import CHROMA_SECONDS, note_activity
from .types import Note, SongInfo, spell

DETAILS = ("ayrıntılı", "basit")
NAMINGS = ("tr", "en")
SURE = 0.5  # ayrıntılı adın güveni bunun altındaysa ad kuşkulu yazılır


@dataclass(frozen=True)
class Quality:
    steps: tuple[int, ...]  # köke uzaklıklar (yarım ton)
    base: str  # "maj" | "min" | "5" | "" (üçlüsüz: majör/minör ayrıca seçilir)
    suffix: str  # akor adındaki yazılışı
    kind: str  # MusicXML <kind>
    cost: float = 0.0  # aynı uyumda sade akor yeğlensin


QUALITIES: dict[str, Quality] = {
    "maj": Quality((0, 4, 7), "maj", "", "major"),
    "min": Quality((0, 3, 7), "min", "m", "minor"),
    "5": Quality((0, 7), "5", "5", "power", 0.10),
    "sus4": Quality((0, 5, 7), "", "sus4", "suspended-fourth", 0.03),
    "sus2": Quality((0, 2, 7), "", "sus2", "suspended-second", 0.035),
    "7": Quality((0, 4, 7, 10), "maj", "7", "dominant", 0.02),
    "m7": Quality((0, 3, 7, 10), "min", "m7", "minor-seventh", 0.02),
    "maj7": Quality((0, 4, 7, 11), "maj", "maj7", "major-seventh", 0.02),
    "6": Quality((0, 4, 7, 9), "maj", "6", "major-sixth", 0.035),
    "m6": Quality((0, 3, 7, 9), "min", "m6", "minor-sixth", 0.035),
    "add9": Quality((0, 2, 4, 7), "maj", "add9", "major", 0.03),
    "madd9": Quality((0, 2, 3, 7), "min", "madd9", "minor", 0.03),
    "9": Quality((0, 2, 4, 7, 10), "maj", "9", "dominant-ninth", 0.04),
    "maj9": Quality((0, 2, 4, 7, 11), "maj", "maj9", "major-ninth", 0.04),
    "m9": Quality((0, 2, 3, 7, 10), "min", "m9", "minor-ninth", 0.04),
    "7sus4": Quality((0, 5, 7, 10), "", "7sus4", "suspended-fourth", 0.04),
    "dim": Quality((0, 3, 6), "min", "dim", "diminished", 0.03),
    "dim7": Quality((0, 3, 6, 9), "min", "dim7", "diminished-seventh", 0.04),
    "m7b5": Quality((0, 3, 6, 10), "min", "m7b5", "half-diminished", 0.035),
    "aug": Quality((0, 4, 8), "maj", "aug", "augmented", 0.05),
}
_NAMES = tuple(QUALITIES)
_STATES = [(root, name) for name in _NAMES for root in range(12)]

_TURKISH = {"C": "Do", "D": "Re", "E": "Mi", "F": "Fa", "G": "Sol", "A": "La", "B": "Si"}
# Kökten yukarı yarım ton sayısı → beşliler çemberinde uzaklık
_FIFTHS_FROM_ROOT = (0, -5, 2, -3, 4, -1, -6, 1, 8, 3, -2, 5)
_ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII")

_LONGEST = 16  # vuruş; bir kerede değerlendirilen en uzun parça
_NOTHING = 0.42  # kalıpla bu kadar bile uyuşmayan parça akor sayılmaz
# Akor değiştirmenin bedeli: ölçü başında, ölçü ortasında, diğer vuruşlarda
_CHANGE = (0.20, 0.25, 0.36)
_SAME_ROOT = 0.75  # kök aynı kalırken bedelin çarpanı
_BASS_WEIGHT = 0.18
_BASS_TONE = 0.4  # ayrı verilen bas notası kromada en az bu kadar duyulur
# Parçanın bütününün payı; kalanı vuruşların tek tek uyumudur. Yalnız bütüne bakılsa art arda
# gelen iki akor (Do + Fa) beş sesli tek akor (Famaj9) gibi okunurdu.
_WHOLE = 0.3
_DIATONIC = 0.02
# Ayrıntı güveni, GuitarSet'te icra edilen akorlara göre ayarlandı: ayrıntılı ad SURE altında
# %22, üstünde %40 dolayında birebir tutuyor (tek gitar, bas kanalı yok).
_MATCH = (0.55, 0.8)
_FIRM_SECONDS = 2.0
_TRUST_POWER = 0.6
_BLIP = 0.3  # sade güveni bundan düşük tek vuruşluk akor öncekine katılır
_FLOOR_DB = (-42.0, -30.0)  # şarkının yüksek yerlerine göre: susku … tam ağırlık

# Hazır ağ (``chordnet.py``) ile birleştirme; değerler GuitarSet'in 00-02 çalgıcılarında seçildi.
_MODEL_WEIGHT = 0.12
_MODEL_FLOOR = -8.0  # en olası akora göre log olasılık; tek vuruş bütün şarkıyı belirlemesin
# Ağın bilmediği akor, bildiği en yakın akorun puanını bu kadar eksiğiyle alır.
_BORROWED: dict[str, tuple[tuple[str, float], ...]] = {
    "5": (("maj", 0.7), ("min", 0.7)),
    "6": (("maj", 1.0),),
    "m6": (("min", 1.0),),
    "add9": (("maj", 1.0),),
    "madd9": (("min", 1.0),),
}
# Kökü iki yöntemde aynı çıkan bu türlerde kromadan okunan ad, güveni en az bu kadarsa kalır.
# İlk satırın türleri (0), kök ayrı çıksa da güven ``_KEPT_ELSEWHERE`` olunca kalır.
_KEPT = {
    **dict.fromkeys(("sus4", "sus2", "7sus4", "add9", "madd9", "6", "m6"), 0.0),
    **dict.fromkeys(("9", "maj9", "m9", "dim", "dim7", "m7b5", "aug"), SURE),
}
_KEPT_ELSEWHERE = 0.8


@dataclass(frozen=True)
class Chord:
    """Bir akor parçası; hem sade (``base``) hem ayrıntılı (``quality``) adını taşır."""

    start: float  # saniye
    end: float
    root: int | None  # 0 = Do … 11 = Si; None: akor yok
    base: str = "N"  # "maj" | "min" | "5" | "N"
    quality: str = "N"  # ``QUALITIES`` anahtarı ya da "N"
    bass: int | None = None  # kökten farklı bas sesi (La/Do♯ gibi)
    confidence: float = 0.0  # 0..1, sade adın güveni
    detail_confidence: float = 0.0  # 0..1, ayrıntılı adın güveni
    fit: float = 0.0  # vuruşların akor kalıbıyla ortalama benzerliği, en çok 1
    beat: int = 0  # ``SongInfo.beats`` içindeki yeri
    beats: int = 1
    measure: int = 0  # ``SongInfo.measure_starts`` içindeki yeri
    beat_in_measure: int = 0
    edited: bool = False  # elle yazıldı ya da süresi elle değiştirildi

    @property
    def sure(self) -> bool:
        """Ayrıntılı ad kuşkusuz mu; sade adda ve 5'li akorda sorulacak ayrıntı yoktur."""
        return self.quality in (self.base, "5") or self.detail_confidence >= SURE

    @property
    def tones(self) -> tuple[int, ...]:
        """Ayrıntılı akorun ses sınıfları, kökten başlayarak."""
        if self.root is None:
            return ()
        return tuple((self.root + s) % 12 for s in QUALITIES[self.quality].steps)

    def simple(self) -> Chord:
        """Yalnız majör/minör/5'li ada indirilmiş hali."""
        return replace(self, quality=self.base, bass=None, detail_confidence=self.confidence)

    def settled(self) -> Chord:
        """Ayrıntısı bırakılmış hali; bas sesi ayrı kanıta dayandığı için kalır."""
        return replace(self, quality=self.base, detail_confidence=self.confidence)

    def name(self, info: SongInfo, naming: str = "tr") -> str:
        """Akor simgesi, ör. "Sibm7/Lab" ya da "Bbm7/Ab"; akor yoksa "N"."""
        if self.root is None:
            return "N"
        if naming not in NAMINGS:
            raise ValueError(f"Akor adları 'tr' ya da 'en' olmalı: {naming}")
        root, bass = (
            (_TURKISH[letter] if naming == "tr" else letter)
            + ("#" if alter > 0 else "b") * abs(alter)
            for letter, alter in (self.spelled(info), self.spelled(info, self.bass))
        )
        return root + QUALITIES[self.quality].suffix + (f"/{bass}" if self.bass is not None else "")

    def spelled(self, info: SongInfo, pitch: int | None = None) -> tuple[str, int]:
        """Kökün ya da akorun ``pitch`` sesinin yazılışı: ``(harf, değişim)``.

        Dizi dışı kökler tona göre pesleşmiş derece sayılır (La majörde Fa, Mi# değil), yalnız
        4. derece tizleşir; minörde yeden de dizidendir. Diğer sesler köke göre yazılır.
        """
        # Beşliler çemberinde yer: Do = 0, Sol = 1
        low = info.fifths + (3 if info.mode == "minor" else 0) - 5
        position = low + (self.root * 7 - low) % 12
        if pitch is not None:
            position += _FIFTHS_FROM_ROOT[(pitch - self.root) % 12]
        return "FCGDAEB"[(position + 1) % 7], (position + 1) // 7

    def degree(self, info: SongInfo) -> str:
        """Tona göre derece, ör. "VI", "iv7", "♭II*"; yıldız ton dışı ses taşıyan akordur."""
        if self.root is None:
            return "N"
        letter, alter = self.spelled(info)
        tonic, _, _ = spell(60 + info.tonic, info.fifths)
        number = ("CDEFGAB".index(letter) - "CDEFGAB".index(tonic)) % 7
        # Aynı harfin dizideki sesine göre değişim; donanım harfin olağan değişimidir.
        usual = next(a for ltr, a, _ in (spell(60 + p, info.fifths) for p in info.scale)
                     if ltr == letter)  # fmt: skip
        sign = ("♯" if alter > usual else "♭") * abs(alter - usual)
        numeral, suffix = _ROMAN[number], QUALITIES[self.quality].suffix
        if self.base == "min":
            numeral, suffix = numeral.lower(), suffix.removeprefix("m")
        suffix = {"dim": "°", "dim7": "°7", "7b5": "ø7", "aug": "+"}.get(suffix, suffix)
        return sign + numeral + suffix + ("" if self.diatonic(info) else "*")

    def diatonic(self, info: SongInfo) -> bool:
        """Bütün sesleri tonun (minörde doğal) dizisinde mi?"""
        return set(self.tones) <= info.scale


def transcribe_chords(
    harmony_audio: np.ndarray,
    sample_rate: int,
    info: SongInfo,
    bass_notes: Sequence[Note] | None = None,
    detail: str = "ayrıntılı",
    posterior: np.ndarray | None = None,
) -> list[Chord]:
    """Şarkının başından sonuna akorlar; akor bulunmayan yerler ``root=None`` parçalarıdır.

    ``harmony_audio`` davulsuz ve vokalsiz karışımdır: vokal ezgisi akora renk sesi katmasın.
    ``bass_notes`` veriliyorsa bas kanalı da katılmaz, kök ve çevrim notalardan okunur (bas
    sesinin 5. harmoniği 5'li akoru majör gösterir); yoksa karışımın pes seslerine bakılır.
    ``detail="basit"`` yalnız majör, minör ve 5'li akor bırakır. ``posterior``, aynı sesten
    hesaplanmış ``chordnet.chord_posterior`` sonucudur; verilirse kromayla birleştirilir.
    """
    if detail not in DETAILS:
        raise ValueError(f"Akor ayrıntısı 'ayrıntılı' ya da 'basit' olmalı: {detail}")
    activity = note_activity(harmony_audio, sample_rate, info.tuning_cents)
    duration = len(harmony_audio) / sample_rate
    chords = chords_from_activity(activity, info, bass_notes, duration, posterior)
    return simplify(chords) if detail == "basit" else chords


def simplify(chords: Sequence[Chord]) -> list[Chord]:
    """Sade adlar; adı aynı kalan komşu parçalar birleşir."""
    return merge([chord.simple() for chord in chords])


def chords_from_activity(
    activity: np.ndarray,
    info: SongInfo,
    bass_notes: Sequence[Note] | None,
    duration: float,
    posterior: np.ndarray | None = None,
) -> list[Chord]:
    beats = np.asarray(info.beats)
    count = max(1, int(np.sum(beats[:-1] < duration - 0.05)))
    beats = beats[: count + 1]
    chroma, level = _beat_chroma(activity, beats)
    bass = _beat_bass(activity, beats, bass_notes, level)
    if bass_notes:
        chroma = np.maximum(chroma, _BASS_TONE * bass)
        chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-9)
    parts = _parts(chroma, bass, level, beats, info)
    if posterior is not None:
        parts = _fused(parts, chroma, bass, level, beats, info, model_scores(posterior, beats))
    return _place(parts, info, duration)


def _parts(chroma, bass, level, beats, info: SongInfo, scores=None) -> list[Chord]:
    found = _decode(chroma, bass, level, beats, info, scores)
    parts = [_describe(chroma, bass, level, a, b, state, info, scores) for a, b, state in found]
    return merge(_settle(merge(parts), beats))


# -- vuruş başına veriler ---------------------------------------------------------------


def _frames(beats: np.ndarray, size: int) -> list[tuple[int, int]]:
    edges = np.clip(np.round(beats / CHROMA_SECONDS).astype(int), 0, size)
    return [(min(a, size - 1), max(b, min(a, size - 1) + 1)) for a, b in itertools.pairwise(edges)]


def _beat_chroma(activity: np.ndarray, beats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(vuruş, 12)`` kroma ve vuruşun ağırlığı (0: susku, 1: ses var)."""
    weight = np.interp(np.arange(len(activity)) + 24, (24, 36, 48, 84, 96), (0.3, 0.5, 1, 1, 0.3))
    strength = np.sqrt(activity) * weight[:, None]
    folded = strength.reshape(-1, 12, activity.shape[1]).sum(axis=0)
    spans = _frames(beats, activity.shape[1])
    mean = np.stack([folded[:, a:b].mean(axis=1) for a, b in spans])
    loud = 10 * np.log10(np.stack([np.square(activity[:, a:b]).sum(axis=0).mean()
                                   for a, b in spans]) + 1e-12)  # fmt: skip
    loud -= np.percentile(loud, 90)
    level = np.interp(loud, _FLOOR_DB, (0, 1))
    return mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9), level


def _beat_bass(
    activity: np.ndarray, beats: np.ndarray, notes: Sequence[Note] | None, level: np.ndarray
) -> np.ndarray:
    """``(vuruş, 12)``: bas sesinin vuruştaki payı; satır toplamı en çok 1."""
    out = np.zeros((len(beats) - 1, 12))
    if notes:
        for note in notes:
            a, b = np.searchsorted(beats, (note.start, note.end), side="right") - 1
            for k in range(max(a, 0), min(b, len(out) - 1) + 1):
                shared = min(note.end, beats[k + 1]) - max(note.start, beats[k])
                out[k, note.pitch % 12] += max(0.0, shared) / (beats[k + 1] - beats[k])
        return out / np.maximum(out.sum(axis=1, keepdims=True), 1)
    # Bas kanalı yoksa: en güçlü sesin yakınında kalan en pes ses
    for k, (a, b) in enumerate(_frames(beats, activity.shape[1])):
        mean = activity[: 60 - 24, a:b].mean(axis=1)
        strong = np.flatnonzero(mean > 0.35 * mean.max(initial=0))
        if len(strong):
            out[k, strong[0] % 12] = 0.8 * level[k]
    return out


# -- bölütleme --------------------------------------------------------------------------


def _templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Durum başına birim uzunlukta, ortalaması sıfır kroma kalıbı; bas kalıbı; bedel."""
    tone = np.zeros((len(_STATES), 12))
    low = np.full((len(_STATES), 12), -0.25)
    cost = np.zeros(len(_STATES))
    for k, (root, name) in enumerate(_STATES):
        quality = QUALITIES[name]
        for step in quality.steps:
            place = (root + step) % 12
            tone[k, place] = 1.0
            # Kök, sonra beşli ve üçlü; renk sesleri basta az beklenir.
            low[k, place] = {0: 1.0, 7: 0.3, 6: 0.3, 8: 0.3, 3: 0.35, 4: 0.35, 10: 0.25}.get(
                step, 0.1
            )
        cost[k] = quality.cost
    tone -= tone.mean(axis=1, keepdims=True)
    return tone / np.linalg.norm(tone, axis=1, keepdims=True), low, cost


_TONES, _LOWS, _COSTS = _templates()


def _prior(info: SongInfo) -> np.ndarray:
    inside = [{(r + s) % 12 for s in QUALITIES[q].steps} <= info.scale for r, q in _STATES]
    return _DIATONIC * np.asarray(inside, dtype=float) - _COSTS


def _fit(chroma: np.ndarray, bass: np.ndarray) -> np.ndarray:
    """Toplanmış kromanın (``(…, 12)``) her durumla uyumu, önsel bedeller hariç."""
    centred = chroma - chroma.mean(axis=-1, keepdims=True)
    size = np.maximum(np.linalg.norm(centred, axis=-1, keepdims=True), 1e-9)
    return (centred / size) @ _TONES.T + _BASS_WEIGHT * bass @ _LOWS.T


def _decode(chroma, bass, level, beats, info, scores=None) -> list[tuple[int, int, int]]:
    """``(ilk vuruş, son vuruş, durum)``; durum ``len(_STATES)`` ise akor yoktur.

    ``scores``: ağın her vuruş ve durum için puanı (``model_scores``).
    """
    count = len(chroma)
    # Süre saniyeyle tartılır: tempo yarım ya da iki kat okunsa da sonuç aynı kalsın.
    weight = np.clip(np.diff(beats), 0.1, 1.2) / 0.5
    place = (np.arange(count) - info.downbeat) % info.beats_per_bar
    change = np.full(count, _CHANGE[2])
    change[place == 0] = _CHANGE[0]
    if info.beats_per_bar == 4:
        change[place == 2] = _CHANGE[1]
    prior = _prior(info)
    sound = np.r_[0, np.cumsum(weight * level)]
    quiet = np.r_[0, np.cumsum(weight * (1 - level))]
    chroma_sum = np.vstack([np.zeros(12), np.cumsum(chroma * (weight * level)[:, None], axis=0)])
    bass_sum = np.vstack([np.zeros(12), np.cumsum(bass * weight[:, None], axis=0)])
    weight_sum = np.r_[0, np.cumsum(weight)]

    single = _fit(chroma, bass) * (weight * level)[:, None]
    single_sum = np.vstack([np.zeros(len(_STATES)), np.cumsum(single, axis=0)])
    if scores is not None:
        extra = _MODEL_WEIGHT * scores * (weight * level)[:, None]
        extra_sum = np.vstack([np.zeros(scores.shape[1]), np.cumsum(extra, axis=0)])

    states = len(_STATES) + 1
    best = np.full((count + 1, states), -np.inf)
    best[0] = 0
    came = np.zeros((count + 1, states, 2), dtype=int)
    for end in range(1, count + 1):
        starts = np.arange(max(0, end - _LONGEST), end)
        voiced = (sound[end] - sound[starts])[:, None]
        total = (weight_sum[end] - weight_sum[starts])[:, None]
        fit = _fit(chroma_sum[end] - chroma_sum[starts], (bass_sum[end] - bass_sum[starts]) / total)
        gain = np.empty((len(starts), states))
        each = single_sum[end] - single_sum[starts]
        gain[:, :-1] = (_WHOLE * fit + prior) * voiced + (1 - _WHOLE) * each
        gain[:, -1] = _NOTHING * voiced[:, 0] + (quiet[end] - quiet[starts])
        if scores is not None:
            gain += extra_sum[end] - extra_sum[starts]
        # Aynı durum bedelsiz sürer; değişim, en iyi önceki durumdan bedelle yapılır.
        leader = best[starts].argmax(axis=1)
        price = np.where(starts > 0, change[starts], 0)[:, None]
        switched = best[starts, leader][:, None] - price
        # Kök aynı kalırken tür değişimi (Lasus4 → La) daha ucuzdur.
        family = best[starts][:, :-1].reshape(len(starts), -1, 12)
        inner = family.argmax(axis=1)
        own = np.take_along_axis(family, inner[:, None], axis=1)[:, 0] - _SAME_ROOT * price
        own = np.c_[np.tile(own, len(_NAMES)), np.full(len(starts), -np.inf)]
        source = np.c_[
            np.tile(inner * 12 + np.arange(12), len(_NAMES)), np.zeros(len(starts), dtype=int)
        ]
        source = np.where(own > switched, source, leader[:, None])
        switched = np.maximum(own, switched)
        stay = best[starts] >= switched
        value = gain + np.where(stay, best[starts], switched)
        pick = value.argmax(axis=0)
        columns = np.arange(states)
        best[end] = value[pick, columns]
        came[end, :, 0] = starts[pick]
        came[end, :, 1] = np.where(stay[pick, columns], columns, source[pick, columns])
    out = []
    end, state = count, int(best[count].argmax())
    while end > 0:
        start, before = came[end, state]
        if out and out[-1][2] == state:
            out[-1] = (int(start), out[-1][1], state)
        else:
            out.append((int(start), end, state))
        end, state = int(start), int(before)
    return out[::-1]


# -- hazır ağla birleştirme ----------------------------------------------------------------


def model_scores(posterior: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """``(vuruş, durum + 1)``: ağın puanı, en olası akorunki 0; son sütun "akor yok"tur."""
    edges = np.clip(np.round(np.asarray(beats) / FRAME_SECONDS).astype(int), 0, len(posterior))
    last = len(posterior) - 1
    mean = np.stack([posterior[min(a, last) : max(b, min(a, last) + 1)].mean(axis=0)
                     for a, b in itertools.pairwise(edges)])  # fmt: skip
    classes = mean[:, 1:].reshape(len(mean), -1, 12)
    known = {name: np.max([classes[:, k] for k, row in enumerate(VOCABULARY) if row[0] == name], 0)
             for name in {row[0] for row in VOCABULARY}}  # fmt: skip
    columns = [
        known[name] if name in known
        else np.max([known[near] - cost for near, cost in _BORROWED[name]], axis=0)
        for name in _NAMES
    ]  # fmt: skip
    scores = np.column_stack([*columns, mean[:, 0]])
    scores = np.clip(scores - scores[:, :-1].max(axis=1, keepdims=True), _MODEL_FLOOR, 0)
    # Ağ, tellere vurarak çalınan (funk) gitarda bütün parçaya "akor yok" diyebiliyor. Böyle
    # yerde ağın sözü geçmez, akor olup olmadığına kromadan karar verilir.
    return scores * (1 - np.exp(mean[:, :1]))


def _fused(plain: Sequence[Chord], chroma, bass, level, beats, info, scores) -> list[Chord]:
    """Ağın puanlarıyla yeniden bulunan akorlar; ``plain`` yalnız kromadan bulunanlardır."""
    before = [chord for chord in plain for _ in range(chord.beats)]
    parts = _parts(chroma, bass, level, beats, info, scores)
    return merge([
        _with_model_third(part, before[part.beat : part.beat + part.beats], scores, info)
        for part in _with_kept_colours(before, parts)
    ])  # fmt: skip


def _with_kept_colours(before: Sequence[Chord], parts: Sequence[Chord]) -> list[Chord]:
    """Ağın bilmediği ya da seyrek gördüğü türlerde kromadan okunan ad ağın önerisine yeğlenir."""
    out: list[Chord] = []
    last: Chord | None = None
    after = (part for part in parts for _ in range(part.beats))
    for beat, (old, new) in enumerate(zip(before, after, strict=True)):
        needed = _KEPT.get(old.quality)
        if old.root != new.root and needed is not None:
            needed = _KEPT_ELSEWHERE if needed == 0 else None
        chosen = old if needed is not None and old.detail_confidence >= needed else new
        if chosen is last:
            out[-1] = replace(out[-1], beats=out[-1].beats + 1)
        else:
            out.append(replace(chosen, beat=beat, beats=1))
        last = chosen
    return out


def _with_model_third(part: Chord, before: Sequence[Chord], scores, info: SongInfo) -> Chord:
    """Sade adı ağın majör/minör seçimine göre yazar; dayanaksız üçlüyü 5'li akora çevirir.

    Ağ 5'li akoru tanımaz, majör ya da minör sayar. Bu yüzden ton dışı bir üçlü, aynı yerin
    yarısında kromada da görülmüyorsa yazılmaz; sus akorun sade adında öbür üçlü denenir.
    """
    if part.root is None:
        return part
    mean = scores[part.beat : part.beat + part.beats].mean(axis=0)
    best = {base: max(mean[k] for k, (root, name) in enumerate(_STATES)
                      if root == part.root and QUALITIES[name].base == base)
            for base in ("maj", "min")}  # fmt: skip

    def unfounded(base: str) -> bool:
        third = (part.root + QUALITIES[base].steps[1]) % 12
        heard = sum(chord.root == part.root and third in chord.tones for chord in before)
        return third not in info.scale and heard < 0.5 * len(before)

    quality = part.quality
    if quality in best and unfounded(quality):
        quality = "5"
    base = QUALITIES[quality].base
    if base not in best:  # sus ve 5'li akorun üçlüsü yoktur
        base = max(best, key=best.get)
        # Minör tonda 5. derecenin majör olması (Rem'de Lasus4 → La) olağandır.
        dominant = info.mode == "minor" and (part.root - info.tonic) % 12 == 7 and base == "maj"
        if quality == "5" and unfounded(base):
            base = "5"
        elif quality != "5" and unfounded(base) and not dominant:
            other = "min" if base == "maj" else "maj"
            base = base if unfounded(other) else other
    return replace(part, base=base, quality=quality)


# -- parçanın adı ------------------------------------------------------------------------


def _describe(chroma, bass, level, a: int, b: int, state: int, info, scores=None) -> Chord:
    empty = Chord(0, 0, None, beat=a, beats=b - a)
    if state == len(_STATES):
        return empty
    root, name = _STATES[state]
    weight = level[a:b, None]
    fit = _fit((chroma[a:b] * weight).sum(axis=0), bass[a:b].mean(axis=0)) + _prior(info)
    if scores is not None:
        fit += _MODEL_WEIGHT * scores[a:b, :-1].mean(axis=0)
    base = QUALITIES[name].base or _third(fit, root, info)
    same = np.array([(r, QUALITIES[q].base or base) == (root, base) for r, q in _STATES])
    own = np.arange(len(_STATES)) == state
    presence = min(1.0, max(0.0, (fit[state] - _NOTHING) / 0.25))
    sure = float(np.clip((fit[same].max() - fit[~same].max()) / 0.12, 0, 1))
    exact = float(np.clip((fit[state] - fit[~own].max()) / 0.08, 0, 1))
    # Tek sesli ezgi ve riffte toplam akora benzese de vuruşlar tek tek benzemez.
    centred = chroma[a:b] - chroma[a:b].mean(axis=1, keepdims=True)
    size = np.maximum(np.linalg.norm(centred, axis=1), 1e-9)
    match = float(np.average(centred @ _TONES[state] / size, weights=level[a:b] + 1e-6))
    exact *= float(np.interp(match, _MATCH, (0, 1)))
    return Chord(
        0, 0, root, base, name, _slash(bass[a:b], root, name),
        confidence=sure * presence, detail_confidence=exact * presence, fit=match,
        beat=a, beats=b - a,
    )  # fmt: skip


def _third(fit: np.ndarray, root: int, info: SongInfo) -> str:
    """Üçlüsü olmayan (sus) akorun sade adı: tondaki üçlü, yoksa daha iyi uyan."""
    minor, major = (root + 3) % 12 in info.scale, (root + 4) % 12 in info.scale
    if minor != major:
        return "min" if minor else "maj"
    return max(("maj", "min"), key=lambda q: fit[_STATES.index((root, q))])


def _slash(bass: np.ndarray, root: int, name: str) -> int | None:
    """Parça boyunca basta duran, kökten farklı ses."""
    total = bass.sum(axis=0)
    lowest = int(total.argmax())
    share = total[lowest] / max(float(total.sum()), 1e-9)
    if lowest == root or total.sum() < 0.4 * len(bass) or bass[0].argmax() != lowest:
        return None
    inside = (lowest - root) % 12 in QUALITIES[name].steps
    return lowest if share >= (0.7 if inside else 0.85) else None


def _settle(parts: list[Chord], beats: np.ndarray) -> list[Chord]:
    """Ayrıntı güvenini süreyle tartar, kuşkulu kırıntıları komşusuna katar."""
    seconds = [float(beats[p.beat + p.beats] - beats[p.beat]) for p in parts]
    out = []
    for k, part in enumerate(parts):
        # Kökü aynı kalan komşular birlikte sayılır: kısa Lasus4, uzun La içinde güvenilirdir.
        run = seconds[k]
        for step in (-1, 1):
            j = k + step
            while 0 <= j < len(parts) and parts[j].root == part.root:
                run += seconds[j]
                j += step
        trust = part.confidence * part.detail_confidence * min(1.0, run / _FIRM_SECONDS)
        out.append(replace(part, detail_confidence=trust**_TRUST_POWER))
    for k, part in enumerate(out):
        near = [out[j] for j in (k - 1, k + 1) if 0 <= j < len(out)]
        if part.root is None or not near:
            continue
        kin = [c for c in near if (c.root, c.base) == (part.root, part.base) and c.sure]
        if kin and not part.sure:
            out[k] = _renamed(part, max(kin, key=lambda c: c.beats))
        elif part.beats == 1 and part.confidence < _BLIP and near[0].root is not None:
            out[k] = _renamed(part, near[0])
    return out


def _renamed(part: Chord, model: Chord) -> Chord:
    return replace(model, beat=part.beat, beats=part.beats)


def merge(parts: Sequence[Chord]) -> list[Chord]:
    """Adı aynı olan komşu parçaları birleştirir; güven, sürelerine göre ortalanır."""
    out: list[Chord] = []
    for part in parts:
        last = out[-1] if out else None
        if last and (last.root, last.quality, last.bass) == (part.root, part.quality, part.bass):
            total = last.beats + part.beats
            mean = {
                name: (getattr(last, name) * last.beats + getattr(part, name) * part.beats) / total
                for name in ("confidence", "detail_confidence", "fit")
            }
            edited = last.edited or part.edited
            out[-1] = replace(last, end=part.end, beats=total, edited=edited, **mean)
        else:
            out.append(part)
    return out


def _place(parts: list[Chord], info: SongInfo, duration: float) -> list[Chord]:
    """Vuruş sıralarından saniye ve ölçü konumu."""
    out = []
    for part in parts:
        after = part.beat - info.downbeat
        measure = after // info.beats_per_bar + (1 if info.downbeat else 0)
        out.append(
            replace(
                part,
                start=max(0.0, info.beats[part.beat]),
                end=min(duration, info.beats[part.beat + part.beats]),
                measure=max(0, measure),
                beat_in_measure=after % info.beats_per_bar if after >= 0 else part.beat,
            )
        )
    return out


# -- elle düzeltme ----------------------------------------------------------------------


@dataclass(frozen=True)
class ChordEdit:
    """Elle düzeltilmiş listedeki bir akor; yeri önceki akorların sürelerinden çıkar."""

    beats: int
    root: int | None  # None: akor yok
    quality: str = "N"
    bass: int | None = None


def edit_chords(
    original: Sequence[Chord], edits: Sequence[ChordEdit], info: SongInfo
) -> list[Chord]:
    """Programın bulduğu akorlar yerine ``edits``; yeri, süresi ve adı aynı kalanlar değişmez.

    Değişenler ``edited`` işareti alır ve kesin sayılır. Aynı adlı komşular birleştirilmez:
    ikiye bölünen akorun yarısı sonra değiştirilebilsin.
    """
    if any(edit.beats < 1 for edit in edits):
        raise ValueError("Her akor en az bir vuruş sürmeli.")
    if sum(edit.beats for edit in edits) != sum(chord.beats for chord in original):
        raise ValueError("Akorların toplam süresi şarkınınkiyle aynı değil.")
    known = {chord.beat: chord for chord in original}
    out, beat = [], 0
    for edit in edits:
        chord = _by_hand(edit, beat, info)
        old = known.get(beat)
        same = old is not None and all(
            getattr(old, name) == getattr(chord, name)
            for name in ("beats", "root", "quality", "bass")
        )
        out.append(old if same else chord)
        beat += edit.beats
    return _place(out, info, original[-1].end)


def _by_hand(edit: ChordEdit, beat: int, info: SongInfo) -> Chord:
    if edit.root is None:
        return Chord(0, 0, None, beat=beat, beats=edit.beats, edited=True)
    if edit.quality not in QUALITIES:
        raise ValueError(f"Bilinmeyen akor türü: {edit.quality}")
    if any(pitch not in range(12) for pitch in (edit.root, edit.bass) if pitch is not None):
        raise ValueError("Akorun kökü ve bası 0 (Do) ile 11 (Si) arasında olmalı.")
    minor = (edit.root + 3) % 12 in info.scale and (edit.root + 4) % 12 not in info.scale
    return Chord(
        0, 0, edit.root,
        base=QUALITIES[edit.quality].base or ("min" if minor else "maj"),
        quality=edit.quality, bass=None if edit.bass == edit.root else edit.bass,
        confidence=1.0, detail_confidence=1.0, fit=1.0, beat=beat, beats=edit.beats, edited=True,
    )  # fmt: skip


def keep_edits(found: Sequence[Chord], before: Sequence[Chord], info: SongInfo) -> list[Chord]:
    """Yeniden bulunan akorlar; ``before`` içinde elle düzeltilmiş olanlar kendi yerinde kalır.

    İki liste aynı vuruşlara göre yazılmış olmalıdır.
    """
    owner = [chord for chord in found for _ in range(chord.beats)]
    for chord in before:
        if chord.edited:
            owner[chord.beat : chord.beat + chord.beats] = [chord] * chord.beats
    out, beat = [], 0
    for _, run in itertools.groupby(owner, key=id):
        group = list(run)
        out.append(replace(group[0], beat=beat, beats=len(group)))
        beat += len(group)
    return _place(out, info, found[-1].end)
