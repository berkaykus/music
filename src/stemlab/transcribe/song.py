"""Şarkının tonu, temposu, ölçüsü ve akort kayması."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .signal import HOP_SECONDS, flux, is_silent, librosa_module, mono
from .types import KeyGuess, SongInfo

_RATE = 22000  # 100'ün katı: 10 ms'lik çerçeve tam sayı örnek olmazsa zaman ekseni kayar

# Krumhansl-Kessler ton profilleri: dizinin her derecesinin müzikteki ağırlığı. Temperley
# profili bu kromayla ilgili majör/minörü daha çok karıştırdı (yapay akor dizilerinde).
_PROFILES = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}
# Şarkılar çoğunlukla ton merkezinde başlar ve biter; ilk ve son seslere verilen ağırlık.
_ENDS_WEIGHT = 0.25
_ENDS_SECONDS = 3.0
_CHROMA_HOP = 1024
CHROMA_SECONDS = _CHROMA_HOP / _RATE
_CHROMA_NOTES = 84  # C1..B7
_HARMONIC_DECAY = 0.8
# Tepeler için: akustik gitar ve piyanoda harmonikler çabuk, bozulmuş gitarda yavaş zayıflar.
_PEAK_DECAYS = (0.5, 0.85)
_FALSE_THIRD = (-14.0, -4.0)  # sent: bozulma ürünü … çalınmış ses
_STEADY_SECONDS = 0.02

METERS = (3, 4, 6)  # elle verilebilen ölçüler; 6 vuruşlu ölçü 6/4 yazılır
TEMPO_RANGE = (20, 400)
# Elle verilen tempo, bulunanın (ya da yarısının, iki katının) bu oranda yakınındaysa odur
_SAME_TEMPO = 0.005
_KEY_PITCH = {
    "C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11,
    "Do": 0, "Re": 2, "Mi": 4, "Fa": 5, "Sol": 7, "La": 9, "Si": 11,
}  # fmt: skip


@dataclass(frozen=True)
class Overrides:
    """Elle verilen tempo, ölçü ve ton; verilmeyen alan kayıttan bulunur."""

    tempo: float | str | None = None  # vuruş/dakika ya da bulunanın "half" / "double" hâli
    beats_per_bar: int | None = None  # ``METERS``'den biri
    bar_shift: int = 0  # bulunan ölçü başı bu kadar vuruş ileri (eksi: geri) alınır
    key: tuple[int, str] | None = None  # (0 = Do … 11 = Si, "major" | "minor")

    def __post_init__(self) -> None:
        if isinstance(self.tempo, str):
            if self.tempo not in ("half", "double"):
                raise ValueError(f"Tempo sayı, 'half' ya da 'double' olmalı: {self.tempo}")
        elif self.tempo is not None and not TEMPO_RANGE[0] <= self.tempo <= TEMPO_RANGE[1]:
            raise ValueError("Tempo dakikada {}-{} vuruş olmalı.".format(*TEMPO_RANGE))
        if self.beats_per_bar is not None and self.beats_per_bar not in METERS:
            raise ValueError(f"Ölçü 3, 4 ya da 6 vuruşlu olabilir: {self.beats_per_bar}")
        if self.key is not None and (self.key[0] not in range(12) or self.key[1] not in _PROFILES):
            raise ValueError(f"Bilinmeyen ton: {self.key}")


AUTOMATIC = Overrides()


def parse_key(text: str) -> tuple[int, str]:
    """ "Am", "F#m", "Bb" ya da "Lam", "Fa#m", "Sib" → ``(ton merkezi, tür)``."""
    found = re.fullmatch(r"(Do|Re|Mi|Fa|Sol|La|Si|[A-G])([#b]?)(m?)", text.strip())
    if not found:
        raise ValueError(f"Ton anlaşılamadı: {text} (örnekler: C, Am, F#m, Bb, Sol, Rem)")
    letter, sign, minor = found.groups()
    tonic = _KEY_PITCH[letter] + {"#": 1, "b": -1}.get(sign, 0)
    return tonic % 12, "minor" if minor else "major"


def analyze_song(
    audio: np.ndarray,
    sample_rate: int,
    drums: np.ndarray | None = None,
    bass: np.ndarray | None = None,
    overrides: Overrides = AUTOMATIC,
) -> SongInfo:
    """Şarkının ton, tempo, ölçü ve akort bilgisi.

    ``audio`` tam karışım olabilir; davulsuz karışım verilirse ton daha güvenilir çıkar.
    ``drums`` verilirse vuruşlar ondan, ``bass`` verilirse ton ve ölçü başı ondan da bulunur.
    """
    return hear_song(audio, sample_rate, drums, bass).info(overrides)


def hear_song(
    audio: np.ndarray,
    sample_rate: int,
    drums: np.ndarray | None = None,
    bass: np.ndarray | None = None,
) -> Heard:
    """``analyze_song``'un sesi inceleyen bölümü; sonucu elle verilen değerlerle de sorulabilir."""
    signal = mono(audio, sample_rate, _RATE)
    if is_silent(signal):
        raise ValueError("Ses boş; ton ve tempo bulunamaz.")
    beat_source = signal
    if drums is not None and not is_silent(drums):
        beat_source = mono(drums, sample_rate, _RATE)
    low = mono(bass, sample_rate, _RATE) if bass is not None and not is_silent(bass) else None

    chroma, tuning = _chroma(signal)
    low_chroma = _chroma(low, tuning)[0] if low is not None else None
    duration = len(signal) / _RATE
    beats, steady, other = _beats(beat_source, duration)
    return Heard(
        keys=rank_keys(chroma, low_chroma),
        beats=beats,
        steady=steady,
        other_tempo=other,
        chroma=chroma if low_chroma is None else chroma + low_chroma,
        beat_source=beat_source,
        duration=duration,
        tuning_cents=100 * tuning,
    )


@dataclass(frozen=True, eq=False)
class Heard:
    """Kayıtta bulunanlar: ton adayları, vuruşlar ve ölçüyü bulmaya yarayan veriler."""

    keys: list[KeyGuess]  # iyiden kötüye, 24 ton
    beats: np.ndarray
    steady: bool
    other_tempo: float | None
    chroma: np.ndarray
    beat_source: np.ndarray
    duration: float
    tuning_cents: float

    def info(self, overrides: Overrides = AUTOMATIC) -> SongInfo:
        best, second = self.keys[0], self.keys[1]
        confidence = float(np.clip((best.score - second.score) / 0.15, 0, 1))
        if overrides.key is not None:
            best = next(k for k in self.keys if (k.tonic, k.mode) == overrides.key)
            confidence = 1.0
        beats, steady, other = self.beats, self.steady, self.other_tempo
        if overrides.tempo is not None:
            (beats, steady), other = self._counted(overrides.tempo), None
        meter, downbeat, sure = _meter(
            beats, self.chroma, self.beat_source, overrides.beats_per_bar
        )
        return SongInfo(
            tempo=float(60 / np.median(np.diff(beats))),
            beats=tuple(float(b) for b in beats),
            downbeat=(downbeat + overrides.bar_shift) % meter,
            beats_per_bar=meter,
            meter_is_guess=not sure,
            steady=steady,
            tempo_alternative=other,
            tonic=best.tonic,
            mode=best.mode,
            key_confidence=confidence,
            alternatives=tuple([k for k in self.keys if k is not best][:4]),
            key_score=best.score,
            tuning_cents=self.tuning_cents,
        )

    def _counted(self, tempo: float | str) -> tuple[np.ndarray, bool]:
        """İstenen tempodaki vuruşlar ve sabitliği.

        Bulunanın yarısı, iki katı ve benzerleri bulunan vuruşlardan türetilir: kayıttan izlenen
        zamanlar korunur. Başka tempoda sabit aralıklı ızgara ataklara en iyi oturduğu yere konur.
        """
        found = 60 / float(np.median(np.diff(self.beats)))
        tempo = found * {"half": 0.5, "double": 2.0}[tempo] if isinstance(tempo, str) else tempo
        steps = round(np.log2(tempo / found))
        if abs(tempo / (found * 2.0**steps) - 1) > _SAME_TEMPO:
            return _cover(self._fixed(60 / tempo), self.duration), True
        beats = self.beats
        for _ in range(steps):
            beats = np.sort(np.r_[beats, (beats[:-1] + beats[1:]) / 2])
        for _ in range(-steps):
            accent = _accents(beats, self.chroma, self.beat_source)
            odd = accent is not None and accent[1::2].mean() > accent[::2].mean()
            first, period = beats[int(odd)], 2 * float(np.median(np.diff(beats)))
            beats = beats[int(odd) :: 2]
            if len(beats) < 2:
                beats = np.array([first, first + period])
        return _cover(beats, self.duration), self.steady

    def _fixed(self, period: float) -> np.ndarray:
        curve = flux(self.beat_source, _RATE)
        curve = np.minimum(curve, np.percentile(curve, 99))
        number = np.arange(max(2, int(self.duration / period)))
        phase = np.arange(0, period, 0.005)
        times = phase[:, None] + number * period
        grid = np.arange(len(curve)) * HOP_SECONDS
        score = np.interp(times, grid, curve, left=0, right=0).mean(axis=1)
        return times[int(score.argmax())]


# -- ton --------------------------------------------------------------------------------


def note_activity(audio: np.ndarray, sample_rate: int, tuning_cents: float) -> np.ndarray:
    """``(84, çerçeve)``: Do1'den başlayarak her yarım tonun gücü; çerçeve ``CHROMA_SECONDS``.

    Yalnız tayf tepeleri alınır: gitar gövdesinin 100 Hz dolayındaki geniş çınlaması ve
    gürültü komşu bölmelere yayılır, çalınan ses kendi yerinde tepe yapar.
    """
    bins = _spectrum(mono(audio, sample_rate, _RATE), tuning_cents / 100)
    return _sounding(_played_peaks(bins), _PEAK_DECAYS)


def _played_peaks(bins: np.ndarray) -> np.ndarray:
    """``(84, çerçeve)`` tepeler; bozulmanın ürettiği büyük üçlü zayıflatılır.

    Bozulmuş gitarda kök + beşli (2f + 3f) kökün 5. harmoniğini doğurur ve 5'li akor majör
    görünür. Bu ses, perdeden çalınan büyük üçlüden 14 sent pestir; ayrım buradan yapılır.
    """
    left, centre, right = (np.log(bins[:, k] + 1e-9) for k in range(3))
    curve = left - 2 * centre + right
    cents = np.where(curve < 0, 0.5 * (left - right) / np.minimum(curve, -1e-6), 0) * 100 / 3
    peak = bins[:, 1] * ((centre >= left) & (centre >= right))
    root = np.zeros_like(peak)
    for step in (16, 28):  # büyük üçlünün bir ve iki oktav altındaki kök
        root[step:] = np.maximum(root[step:], peak[:-step])
    return peak * np.where(root > peak, np.interp(cents, _FALSE_THIRD, (0, 1)), 1)


def _spectrum(signal: np.ndarray, tuning: float) -> np.ndarray:
    """``(84, 3, çerçeve)`` genlik. Üç bölmenin ortadaki notanın tam yeridir."""
    librosa = librosa_module()
    spectrum = np.abs(
        librosa.cqt(
            signal, sr=_RATE, hop_length=_CHROMA_HOP, fmin=librosa.note_to_hz("C1"),
            n_bins=3 * _CHROMA_NOTES, bins_per_octave=36,
            tuning=3 * tuning,  # librosa bölme cinsinden ister; bölme yarım tonun üçte biri
        )
    )  # fmt: skip
    spectrum = np.pad(spectrum, ((1, 1), (0, 0)))[: 3 * _CHROMA_NOTES]
    return spectrum.reshape(_CHROMA_NOTES, 3, -1)


def _sounding(notes: np.ndarray, decays: Sequence[float]) -> np.ndarray:
    """``(84, çerçeve)`` tayfı harmonikli notaların toplamı olarak çözer.

    Düz kromada bir notanın 5. harmoniği majör üçlüsü gibi görünür; bozulmuş gitarda minör
    parça bu yüzden majör sanılır. ``decays``: harmonikten harmoniğe zayıflama; birden çoksa
    her nota kendine en iyi uyanların karışımıdır.
    """
    harmonic = np.arange(1, 13)
    row = np.round(12 * np.log2(harmonic)).astype(int)
    shapes = np.zeros((_CHROMA_NOTES, len(decays) * _CHROMA_NOTES))
    for column in range(shapes.shape[1]):
        kind, note = divmod(column, _CHROMA_NOTES)
        inside = note + row < _CHROMA_NOTES
        level = decays[kind] ** (harmonic[inside] - 1)
        np.add.at(shapes[:, column], note + row[inside], level)
    shapes /= np.linalg.norm(shapes, axis=0)
    weight = shapes.T @ notes + 1e-9
    target, square = shapes.T @ notes, shapes.T @ shapes
    for _ in range(60):  # negatif olmayan en küçük kareler, çarpımsal güncelleme
        weight *= target / (square @ weight + 1e-9)
    return weight.reshape(len(decays), _CHROMA_NOTES, -1).sum(axis=0)


def _chroma(signal: np.ndarray, tuning: float | None = None) -> tuple[np.ndarray, float]:
    """``(12, çerçeve)`` ses sınıfı gücü ve akort kayması (yarım ton)."""
    if tuning is None:
        tuning = _tuning(librosa_module(), signal)
    # Akort dışı enerji de sayılır: ton, tepelerden çok toplam dağılımdan okunur.
    notes = np.sqrt(np.square(_spectrum(signal, tuning)).mean(axis=1))
    weight = _sounding(notes, (_HARMONIC_DECAY,))
    # Gürültülü bölümler toplamı ele geçirmesin: düzey karekökle sıkıştırılır.
    return np.sqrt(weight).reshape(-1, 12, weight.shape[1]).sum(axis=0), tuning


def _tuning(librosa, signal: np.ndarray) -> float:
    """Akort kayması (yarım ton). Tayf tepelerinin yarım tona göre ağırlıklı dairesel ortalaması;
    ``librosa.estimate_tuning``'in çubuk grafiği 1 sentten kaba kalır ve ±50'de kararsızdır."""
    frequency, power = librosa.piptrack(
        y=signal, sr=_RATE, n_fft=4096, hop_length=2048, fmin=80, fmax=2000, threshold=0.1
    )
    chosen = power > np.median(power[power > 0]) if (power > 0).any() else power > 0
    if not chosen.any():
        return 0.0
    angle = 2 * np.pi * 12 * np.log2(frequency[chosen] / 440)
    return float(np.angle(np.sum(np.sqrt(power[chosen]) * np.exp(1j * angle))) / (2 * np.pi))


def rank_keys(chroma: np.ndarray, bass: np.ndarray | None = None) -> list[KeyGuess]:
    """``(12, çerçeve)`` kromaya göre 24 ton, iyiden kötüye.

    Bas varsa şarkının ilk ve son sesleri ondan okunur; akorun kökünü en açık o verir.
    """

    def unit(values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = values - values.mean()
        return values / max(float(np.linalg.norm(values)), 1e-12)

    power = np.square(chroma)
    total = power.sum(axis=0)
    # Her çerçeve benzer ağırlıkta: gürültülü bölüm sonucu tek başına belirlemesin
    histogram = unit((power / (total + 0.1 * np.percentile(total, 90) + 1e-12)).sum(axis=1))

    edge = np.square(chroma if bass is None else bass)
    loud = edge.sum(axis=0)
    sounding = np.flatnonzero(loud > 0.05 * np.percentile(loud, 95))
    ends = np.zeros(12)
    if len(sounding):
        count = int(_ENDS_SECONDS * _RATE / _CHROMA_HOP)
        ends = unit(edge[:, sounding[:count]].sum(axis=1))
        ends = ends + unit(edge[:, sounding[-count:]].sum(axis=1))
    keys = [
        KeyGuess(
            tonic, mode,
            float(histogram @ np.roll(unit(profile), tonic) + _ENDS_WEIGHT * ends[tonic]),
        )
        for mode, profile in _PROFILES.items()
        for tonic in range(12)
    ]  # fmt: skip
    return sorted(keys, key=lambda k: -k.score)


# -- tempo --------------------------------------------------------------------------------


def _beats(signal: np.ndarray, duration: float) -> tuple[np.ndarray, bool, float | None]:
    """Kaydı baştan sona örten vuruşlar, temponun sabitliği ve olası diğer tempo."""
    librosa = librosa_module()
    envelope = flux(signal, _RATE)
    rate, hop = round(1 / HOP_SECONDS), 1
    grid = np.arange(len(envelope)) * HOP_SECONDS
    found = np.zeros(0)
    if envelope.max(initial=0) > 0:
        _, index = librosa.beat.beat_track(
            onset_envelope=envelope, sr=rate, hop_length=hop, start_bpm=115, trim=False
        )
        found = np.asarray(index) * HOP_SECONDS
    if len(found) < 4:
        return np.arange(0, max(duration, 1) + 0.5, 0.5), False, None

    period = float(np.median(np.diff(found)))
    # Atlanan ya da çift sayılan vuruşlara karşı: her vuruşun sırası aralıktan bulunur.
    number = np.cumsum(np.r_[0, np.maximum(np.round(np.diff(found) / period), 0)])
    for _ in range(4):
        slope, start = np.polyfit(number, found, 1)
        near = np.abs(found - start - slope * number) < 0.1
        if near.sum() < 4:
            break
        slope, start = np.polyfit(number[near], found[near], 1)
        number = np.round((found - start) / slope)
    steady_start, steady_period = _best_line(envelope, grid, start, slope, duration)
    residual = (
        found - steady_start - steady_period * np.round((found - steady_start) / steady_period)
    )
    steady = bool(np.median(np.abs(residual)) < _STEADY_SECONDS)
    if steady:
        first = steady_start % steady_period
        beats = np.arange(first, duration + steady_period, steady_period)
    else:
        beats = _smooth_beats(found, period)
    beats = _cover(beats, duration)
    return beats, steady, _other_tempo(envelope, float(np.median(np.diff(beats))))


def _best_line(
    envelope: np.ndarray, grid: np.ndarray, start: float, period: float, duration: float
) -> tuple[float, float]:
    """Sabit tempolu ızgarayı atak eğrisinin üstüne en iyi oturtan başlangıç ve aralık."""
    count = int(duration / period)
    number = np.arange(count)
    middle = count // 2
    curve = np.minimum(envelope, np.percentile(envelope, 99))
    best = (-1.0, start, period)
    for spread, points in ((0.012, 81), (0.0008, 41)):
        _, centre, base = best
        anchor = centre + middle * base
        for trial in base * (1 + np.linspace(-spread, spread, points)):
            shift = np.arange(-0.06, 0.0601, 0.005)
            times = anchor + shift[:, None] + (number - middle) * trial
            score = np.interp(times, grid, curve, left=0, right=0).mean(axis=1)
            k = int(score.argmax())
            if score[k] > best[0]:
                best = (float(score[k]), float(times[k, 0]), float(trial))
    return best[1], best[2]


def _smooth_beats(found: np.ndarray, period: float) -> np.ndarray:
    """Değişken tempoda vuruş zamanlarındaki titremeyi giderir, boşlukları doldurur."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    out = [float(found[0])]
    for time in found[1:]:
        gap = time - out[-1]
        if gap < 0.5 * period:
            continue
        missing = max(1, round(gap / period))
        out.extend(out[-1] + gap * np.arange(1, missing + 1) / missing)
    beats = np.asarray(out)
    number = np.arange(len(beats))
    slope, start = np.polyfit(number, beats, 1)
    drift = beats - start - slope * number
    drift = gaussian_filter1d(median_filter(drift, 5, mode="nearest"), 1.0, mode="nearest")
    return np.maximum.accumulate(start + slope * number + drift + 1e-6 * number)


def _cover(beats: np.ndarray, duration: float) -> np.ndarray:
    """Vuruşları kaydın iki ucuna uzatır. İlk vuruş 0'dan en çok üç çeyrek vuruş öncedir."""
    head = float(np.median(np.diff(beats[:9])))
    tail = float(np.median(np.diff(beats[-9:])))
    before = int(np.ceil(beats[0] / head - 0.25))
    if before > 0:
        beats = np.r_[beats[0] - head * np.arange(before, 0, -1), beats]
    after = max(0, int(np.ceil((duration - beats[-1]) / tail)))
    return np.r_[beats, beats[-1] + tail * np.arange(1, after + 1)]


def _other_tempo(envelope: np.ndarray, period: float) -> float | None:
    """Yarım ve iki kat okumalardan atak eğrisinde daha belirgin olanı (vuruş/dakika)."""
    curve = envelope - envelope.mean()
    size = 1 << (2 * len(curve)).bit_length()
    power = np.fft.irfft(np.square(np.abs(np.fft.rfft(curve, size))), size)

    def strength(seconds: float) -> float:
        return float(np.interp(seconds / HOP_SECONDS, np.arange(len(curve)), power[: len(curve)]))

    options = [p for p in (period / 2, period * 2) if 60 / 220 <= p <= 60 / 45]
    return 60 / max(options, key=strength) if options else None


# -- ölçü --------------------------------------------------------------------------------


def _accents(beats: np.ndarray, chroma: np.ndarray, signal: np.ndarray) -> np.ndarray | None:
    """Vuruş başına ölçü başı olma belirtisi: akor değişimi ve pes vuruş (kick, bas)."""
    count = len(beats) - 1
    if count < 16:
        return None
    frame = np.clip((beats * _RATE / _CHROMA_HOP).astype(int), 0, chroma.shape[1] - 1)
    mean = np.stack(
        [chroma[:, a : max(b, a + 1)].mean(axis=1) for a, b in itertools.pairwise(frame)]
    )
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    change = np.zeros(count)
    # İki vuruşluk pencereler: geçiş notası değil akor değişimi ölçülsün
    pair = mean[:-1] + mean[1:]
    pair /= np.maximum(np.linalg.norm(pair, axis=1, keepdims=True), 1e-9)
    change[2:-1] = 1 - np.sum(pair[2:] * pair[:-2], axis=1)

    def at_beats(low: float, high: float) -> np.ndarray:
        curve = flux(signal, _RATE, low, high)
        index = np.clip(np.round(beats[:count] / HOP_SECONDS).astype(int), 0, len(curve) - 1)
        reach = np.clip(index[:, None] + np.arange(-3, 4), 0, len(curve) - 1)
        return curve[reach].max(axis=1)

    def score(values: np.ndarray) -> np.ndarray:
        values = np.minimum(values, np.percentile(values, 95))
        return (values - values.mean()) / max(float(values.std()), 1e-9)

    return score(change) + 0.7 * score(at_beats(30, 120)) - 0.4 * score(at_beats(1500, 6000))


def _meter(
    beats: np.ndarray, chroma: np.ndarray, signal: np.ndarray, known: int | None = None
) -> tuple[int, int, bool]:
    """``(ölçüdeki vuruş, ilk ölçü başının sırası, güvenilir mi)``.

    Vuruş başına belirtilerin 3 ya da 4'te bir yinelenmesine bakılır. ``known``: ölçü elle
    verilmiştir, yalnız başı aranır.
    """
    accent = _accents(beats, chroma, signal)
    if accent is None:
        return known or 4, 0, False
    count = len(accent)

    def contrast(size: int) -> np.ndarray:
        """Her başlangıç için o vuruşların ortalaması, bölüm bölüm ölçülüp toplanmış."""
        return np.array([accent[k::size].mean() for k in range(size)])

    def strength(size: int) -> float:
        """Vuruş dizisinin ``size`` adım ötelenmiş haliyle benzerliği."""
        near = [float(np.mean(accent[: -k * size] * accent[k * size :])) for k in (1, 2, 3)]
        return float(np.mean(near)) / max(float(accent.var()), 1e-9)

    four, three = strength(4), strength(3)
    meter = known or (3 if three > four + 0.1 else 4)
    phases = contrast(meter)
    order = np.sort(phases)[::-1]
    spread = float(accent.std()) / np.sqrt(count / meter)
    sure = known is not None or abs(three - four) > 0.15
    sure = sure and order[0] - order[1] > 3 * spread
    return meter, int(phases.argmax()), bool(sure)
