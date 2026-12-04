"""Fixed opponents, each a probability table over all infosets."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import game

CFR_PATH = Path(__file__).resolve().parent.parent / "opponents" / "cfr_plus.npy"


def _strength(rank: int, board_slot: int) -> str:
    if board_slot == 0:                      # round 1: private card only
        return ("weak", "medium", "strong")[rank]
    if rank == board_slot - 1:               # paired the board
        return "strong"
    return "medium" if rank == 2 else "weak"


def _table(rule) -> np.ndarray:
    T = np.zeros((game.NUM_INFOSETS, game.NUM_ACTIONS))
    for i, (nid, r, b) in enumerate(game.INFOSETS):
        legal = game.LEGAL_MASK[i]
        facing = bool(legal[game.FOLD])
        w = np.array(rule(facing, _strength(r, b)), dtype=float) * legal
        T[i] = w / w.sum()
    return T


def calling_station() -> np.ndarray:
    """Almost always checks or calls, rarely folds or raises."""
    return _table(lambda facing, s: (0.05, 0.9, 0.05) if facing else (0.0, 0.9, 0.1))


def maniac() -> np.ndarray:
    """Raises most of the time regardless of the cards."""
    return _table(lambda facing, s: (0.1, 0.3, 0.6) if facing else (0.0, 0.3, 0.7))


def rock() -> np.ndarray:
    """Plays by hand strength: folds weak hands, raises strong ones."""
    rules = {
        "weak":   ((0.8, 0.2, 0.0), (0.0, 0.9, 0.1)),
        "medium": ((0.2, 0.7, 0.1), (0.0, 0.7, 0.3)),
        "strong": ((0.0, 0.3, 0.7), (0.0, 0.2, 0.8)),
    }
    return _table(lambda facing, s: rules[s][0] if facing else rules[s][1])


def cfr_plus() -> np.ndarray:
    """Near-Nash policy from OpenSpiel CFR+ (see scripts/make_cfr_opponent.py)."""
    return np.load(CFR_PATH)


OPPONENTS = {
    "calling_station": calling_station,
    "maniac": maniac,
    "rock": rock,
    "cfr": cfr_plus,
}


def get(name: str) -> np.ndarray:
    return OPPONENTS[name]()
