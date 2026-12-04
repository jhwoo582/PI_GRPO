"""Exact evaluation by enumerating the full game tree.

Policies are tables of shape (NUM_INFOSETS, 3) with probabilities over
(fold, call, raise). Every quantity here is exact: the 120 equally likely
deals are handled as a vector and the betting tree is walked once.
"""
from __future__ import annotations

import numpy as np

from . import game

_N = len(game.DEALS)

# Infoset index of the acting player for every (node, deal).
_NODE_INFO = np.full((len(game.TREE), _N), -1, dtype=np.int64)
for _node in game.TREE:
    if _node.player >= 0:
        p = _node.player
        slot = game.DEAL_RANKS[:, 2] + 1 if _node.round == 1 else np.zeros(_N, dtype=np.int64)
        _NODE_INFO[_node.id] = game.INFO_INDEX[_node.id, game.DEAL_RANKS[:, p], slot]

# Payoff to player 0 at every terminal node for every deal.
_TERM_P0 = np.zeros((len(game.TREE), _N))
for _node in game.TREE:
    if _node.terminal:
        _TERM_P0[_node.id] = [game.terminal_payoff(_node, d)[0] for d in game.DEALS]


def _payoff(node_id: int, seat: int) -> np.ndarray:
    v = _TERM_P0[node_id]
    return v if seat == 0 else -v


def _ev(node_id: int, learner: np.ndarray, opp: np.ndarray, seat: int) -> np.ndarray:
    node = game.TREE[node_id]
    if node.terminal:
        return _payoff(node_id, seat)
    table = learner if node.player == seat else opp
    probs = table[_NODE_INFO[node_id]]
    out = np.zeros(_N)
    for a, child in node.children.items():
        out += probs[:, a] * _ev(child, learner, opp, seat)
    return out


def value(learner: np.ndarray, opp: np.ndarray, seat: int | None = None) -> float:
    """Expected chips per hand for `learner` against `opp`.
    seat=None averages over both seats."""
    if seat is None:
        return 0.5 * (value(learner, opp, 0) + value(learner, opp, 1))
    return float(_ev(game.ROOT, learner, opp, seat).mean())


def _br(node_id: int, reach: np.ndarray, opp: np.ndarray, seat: int, choice: dict) -> np.ndarray:
    node = game.TREE[node_id]
    if node.terminal:
        return _payoff(node_id, seat)
    info = _NODE_INFO[node_id]
    if node.player != seat:
        probs = opp[info]
        out = np.zeros(_N)
        for a, child in node.children.items():
            out += probs[:, a] * _br(child, reach * probs[:, a], opp, seat, choice)
        return out
    vals = {a: _br(child, reach, opp, seat, choice) for a, child in node.children.items()}
    out = np.zeros(_N)
    for i in np.unique(info):
        mask = info == i
        best = max(vals, key=lambda a: float((reach[mask] * vals[a][mask]).sum()))
        choice[int(i)] = best
        out[mask] = vals[best][mask]
    return out


def best_response(opp: np.ndarray, seat: int | None = None) -> tuple[float, np.ndarray]:
    """Value of the best response to `opp` and the BR policy table."""
    table = np.zeros((game.NUM_INFOSETS, game.NUM_ACTIONS))
    seats = [0, 1] if seat is None else [seat]
    vals = []
    for s in seats:
        choice: dict[int, int] = {}
        vals.append(float(_br(game.ROOT, np.ones(_N), opp, s, choice).mean()))
        for i, a in choice.items():
            table[i, a] = 1.0
    # infosets never reached keep a uniform legal distribution
    empty = table.sum(1) == 0
    table[empty] = game.LEGAL_MASK[empty] / game.LEGAL_MASK[empty].sum(1, keepdims=True)
    return float(np.mean(vals)), table


def uniform_table() -> np.ndarray:
    m = game.LEGAL_MASK.astype(float)
    return m / m.sum(1, keepdims=True)


def exploitability(table: np.ndarray) -> float:
    """Mean gain of a best responder against `table` (0 at Nash)."""
    return best_response(table)[0]


class Scorer:
    """Normalized score = (V(pi) - V(uniform)) / (V(BR) - V(uniform))."""

    def __init__(self, opp: np.ndarray):
        self.opp = opp
        self.v_uniform = value(uniform_table(), opp)
        self.v_br, _ = best_response(opp)

    def __call__(self, table: np.ndarray) -> tuple[float, float]:
        v = value(table, self.opp)
        return v, (v - self.v_uniform) / (self.v_br - self.v_uniform)
