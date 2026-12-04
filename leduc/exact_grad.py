"""Differentiable exact value: V(pi) vs a fixed opponent as a torch function.

Gives the true policy gradient, used to (1) check that the policy class can
reach the best response and (2) measure how well each GRPO variant's
stochastic gradient matches the true one.
"""
from __future__ import annotations

import numpy as np
import torch

from . import evaluate, game

_NODE_INFO = torch.from_numpy(evaluate._NODE_INFO)
_TERM = torch.from_numpy(evaluate._TERM_P0)


def _ev(node_id, probs, opp, seat):
    node = game.TREE[node_id]
    if node.terminal:
        v = _TERM[node_id]
        return v if seat == 0 else -v
    table = probs if node.player == seat else opp
    p = table[_NODE_INFO[node_id]]
    out = 0
    for a, child in node.children.items():
        out = out + p[:, a] * _ev(child, probs, opp, seat)
    return out


def value(probs: torch.Tensor, opp: np.ndarray) -> torch.Tensor:
    """Mean over both seats of the expected chips per hand."""
    opp_t = torch.from_numpy(opp)
    probs = probs.double()
    return 0.5 * (_ev(game.ROOT, probs, opp_t, 0).mean() + _ev(game.ROOT, probs, opp_t, 1).mean())
