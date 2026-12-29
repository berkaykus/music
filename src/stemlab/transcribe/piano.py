"""Piyano notalarını iki ele (portelere) dağıtma."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from .types import QuantizedNote

RIGHT, LEFT = 1, 2  # üst ve alt porte
_REACH = 14  # bir elin rahat açıldığı aralık (yarım ton)
_FINGERS = 5
_MIDDLE_C = 60
_SPLITS = np.arange(41, 85)  # bölme noktası: bundan tiz ve buna eşit notalar sağ eldedir


def split_hands(notes: Sequence[QuantizedNote]) -> list[int]:
    """Her nota için ``RIGHT`` ya da ``LEFT``; sıra ``notes`` ile aynıdır.

    Her adımda bir bölme noktası seçilir: elin açıklığı ve parmak sayısı aşılmasın, nokta
    adımdan adıma az oynasın ve Do4'ten gereksiz uzaklaşmasın, bir akorun geniş aralığına düşsün.
    """
    if not notes:
        return []
    order = sorted(range(len(notes)), key=lambda k: notes[k].step)
    groups = [list(g) for _, g in itertools.groupby(order, key=lambda k: notes[k].step)]
    move = 0.12 * np.abs(_SPLITS[:, None] - _SPLITS)
    score = np.zeros(len(_SPLITS))
    links = []
    for group in groups:
        total = score + move
        links.append(total.argmin(axis=1))
        pitches = np.sort([notes[k].pitch for k in group])
        score = total.min(axis=1) + [_price(pitches, split) for split in _SPLITS]
    hands = [RIGHT] * len(notes)
    state = int(score.argmin())
    for group, link in zip(reversed(groups), reversed(links), strict=True):
        for k in group:
            if notes[k].pitch < _SPLITS[state]:
                hands[k] = LEFT
        state = int(link[state])
    return hands


def _price(pitches: np.ndarray, split: int) -> float:
    at = int(np.searchsorted(pitches, split))
    price = 0.04 * abs(split - _MIDDLE_C)
    for hand in (pitches[:at], pitches[at:]):
        if len(hand):
            price += 1.0 * max(0, hand[-1] - hand[0] - _REACH) + 3.0 * max(0, len(hand) - _FINGERS)
    if 0 < at < len(pitches):  # bitişik sesler aynı elde kalsın
        price += 0.15 * max(0, 7 - (pitches[at] - pitches[at - 1]))
    return price
