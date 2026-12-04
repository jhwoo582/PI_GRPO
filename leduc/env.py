"""Step-by-step Leduc environment with a privileged-information (PI) API.

The policy only ever receives `observation(player)` (own card, board if
revealed, betting history). `privileged()` exposes the hidden cards and is
used only to build GRPO groups and baselines during training.
"""
from __future__ import annotations

import numpy as np

from . import game


class LeducEnv:
    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.deal = np.zeros(3, dtype=np.int64)
        self.node = game.ROOT

    # -- episode control ---------------------------------------------------
    def reset(self, deal=None) -> "LeducEnv":
        """Start a hand. `deal` = (p0 card, p1 card, board card) fixes the
        hidden cards (PI); otherwise they are drawn uniformly."""
        if deal is None:
            deal = self.rng.permutation(game.NUM_CARDS)[:3]
        self.deal = np.asarray(deal, dtype=np.int64).copy()
        self.node = game.ROOT
        return self

    def clone(self) -> "LeducEnv":
        env = LeducEnv(self.rng)
        env.deal = self.deal.copy()
        env.node = self.node
        return env

    def step(self, action: int) -> None:
        node = game.TREE[self.node]
        if action not in node.legal:
            raise ValueError(f"illegal action {action} at {node.history}")
        self.node = node.children[action]

    # -- queries -------------------------------------------------------------
    @property
    def current_player(self) -> int:
        return game.TREE[self.node].player

    def is_terminal(self) -> bool:
        return bool(game.TREE[self.node].terminal)

    def legal_actions(self) -> tuple[int, ...]:
        return game.TREE[self.node].legal

    def returns(self) -> tuple[float, float]:
        return game.terminal_payoff(game.TREE[self.node], self.deal)

    def board_visible(self) -> bool:
        return game.TREE[self.node].round == 1

    def info_index(self, player: int) -> int:
        return game.info_index(self.node, self.deal, player)

    def observation(self, player: int) -> np.ndarray:
        return game.FEATURES[self.info_index(player)]

    def privileged(self) -> dict:
        """Hidden information, available to the trainer only."""
        return {"cards": (int(self.deal[0]), int(self.deal[1])),
                "board": int(self.deal[2])}
