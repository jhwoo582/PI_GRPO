"""MLP policy over observations. The policy never sees hidden cards.

Because Leduc has only 288 (rank-based) infosets, we run the network once
per update on all of them and roll out from the resulting probability table.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import game

_X = torch.from_numpy(game.FEATURES)
_MASK = torch.from_numpy(game.LEGAL_MASK)


class Policy(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(game.FEATURE_DIM, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, game.NUM_ACTIONS),
        )
        # start close to the uniform legal policy
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def log_probs(self) -> torch.Tensor:
        """Log-probabilities for every infoset, shape (NUM_INFOSETS, 3)."""
        logits = self.net(_X).masked_fill(~_MASK, -1e9)
        return torch.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def table(self) -> np.ndarray:
        return self.log_probs().exp().numpy().astype(np.float64)


class TabularPolicy(nn.Module):
    """One logit vector per infoset (softmax over legal actions).

    Default policy. With exact gradients the shared-parameter MLP above
    plateaus at about 0.78 of the best-response gain, while this policy
    reaches 1.0 (see README, policy-class check), so it keeps the
    comparison about the advantage estimator, not function approximation."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(game.NUM_INFOSETS, game.NUM_ACTIONS))

    def log_probs(self) -> torch.Tensor:
        return torch.log_softmax(self.logits.masked_fill(~_MASK, -1e9), dim=-1)

    @torch.no_grad()
    def table(self) -> np.ndarray:
        return self.log_probs().exp().numpy().astype(np.float64)


def make(kind: str = "tabular", hidden: int = 64) -> nn.Module:
    return TabularPolicy() if kind == "tabular" else Policy(hidden)
