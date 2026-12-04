"""Leduc Hold'em rules as a precomputed betting tree.

Rules (match OpenSpiel `leduc_poker`, verified in tests/test_openspiel_match.py):
  * 6 cards: ranks J, Q, K with two suits. Card id c has rank c // 2.
  * Each player antes 1 chip and gets one private card.
  * Two betting rounds; player 0 acts first in both. Raise size is 2 in
    round 1 and 4 in round 2, at most 2 raises per round.
  * Actions: 0 = fold (only when facing a bet), 1 = check/call, 2 = bet/raise.
  * After round 1 a public board card is revealed.
  * Showdown: pairing the board wins, otherwise the higher rank wins,
    equal ranks split the pot.

The betting structure does not depend on the cards, so the whole game is a
small betting tree (`TREE`) plus a deal (p0 card, p1 card, board card).
Everything else (environment, rollouts, exact evaluation) walks this tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
NUM_ACTIONS = 3
NUM_CARDS = 6
NUM_RANKS = 3
RAISE_SIZE = (2, 4)
MAX_RAISES = 2
ACTION_CHARS = "fcr"


def rank(card: int) -> int:
    return card // 2


@dataclass
class Node:
    id: int
    round: int                      # 0 or 1
    player: int                     # player to act, -1 if terminal
    history: tuple[str, str]        # betting string per round, e.g. ("cr", "")
    contrib: tuple[int, int]        # chips put in by each player
    raises: int                     # raises made in the current round
    legal: tuple[int, ...] = ()
    children: dict[int, int] = field(default_factory=dict)
    terminal: str = ""              # "", "fold", "showdown"
    folder: int = -1


def _build_tree() -> list[Node]:
    nodes: list[Node] = []

    def add(rnd, history, contrib, raises, player, terminal="", folder=-1):
        node = Node(len(nodes), rnd, player, history, contrib, raises,
                    terminal=terminal, folder=folder)
        nodes.append(node)
        if terminal:
            return node.id
        facing_bet = contrib[player] < contrib[1 - player]
        legal = []
        if facing_bet:
            legal.append(FOLD)
        legal.append(CALL)
        if raises < MAX_RAISES:
            legal.append(RAISE)
        node.legal = tuple(legal)
        for a in legal:
            node.children[a] = expand(node, a)
        return node.id

    def expand(node: Node, a: int) -> int:
        p, o = node.player, 1 - node.player
        hist = list(node.history)
        hist[node.round] += ACTION_CHARS[a]
        hist = tuple(hist)
        contrib = list(node.contrib)
        if a == FOLD:
            return add(node.round, hist, tuple(contrib), node.raises, -1,
                       terminal="fold", folder=p)
        if a == CALL:
            contrib[p] = contrib[o]
            round_over = len(node.history[node.round]) >= 1
            if not round_over:
                return add(node.round, hist, tuple(contrib), node.raises, o)
            if node.round == 0:
                return add(1, hist, tuple(contrib), 0, 0)
            return add(1, hist, tuple(contrib), node.raises, -1, terminal="showdown")
        # RAISE
        contrib[p] = contrib[o] + RAISE_SIZE[node.round]
        return add(node.round, hist, tuple(contrib), node.raises + 1, o)

    add(0, ("", ""), (1, 1), 0, 0)
    return nodes


TREE: list[Node] = _build_tree()
ROOT = 0

# All ordered deals (p0 card, p1 card, board card), each with probability 1/120.
DEALS = np.array(list(permutations(range(NUM_CARDS), 3)), dtype=np.int64)
DEAL_RANKS = DEALS // 2


def showdown_winner(c0: int, c1: int, board: int) -> int:
    """Return 0 or 1 for the winner, -1 for a split pot."""
    r0, r1, rb = rank(c0), rank(c1), rank(board)
    s0 = 10 + r0 if r0 == rb else r0
    s1 = 10 + r1 if r1 == rb else r1
    if s0 == s1:
        return -1
    return 0 if s0 > s1 else 1


def terminal_payoff(node: Node, deal) -> tuple[float, float]:
    """Chips won by (player 0, player 1) at a terminal node."""
    c0, c1 = node.contrib
    if node.terminal == "fold":
        return (-c0, c0) if node.folder == 0 else (c1, -c1)
    w = showdown_winner(deal[0], deal[1], deal[2])
    if w == -1:
        return (0.0, 0.0)
    return (c1, -c1) if w == 0 else (-c0, c0)


# ---------------------------------------------------------------------------
# Information sets. A player's information = (betting node, own rank, board
# rank if revealed). Suits never matter in Leduc, so infosets use ranks only.
# ---------------------------------------------------------------------------
PLAYER_NODES = [n.id for n in TREE if n.player >= 0]
INFO_INDEX = np.full((len(TREE), NUM_RANKS, NUM_RANKS + 1), -1, dtype=np.int64)
INFOSETS: list[tuple[int, int, int]] = []   # (node id, own rank, board slot)
for nid in PLAYER_NODES:
    boards = [0] if TREE[nid].round == 0 else [1, 2, 3]
    for r in range(NUM_RANKS):
        for b in boards:
            INFO_INDEX[nid, r, b] = len(INFOSETS)
            INFOSETS.append((nid, r, b))
NUM_INFOSETS = len(INFOSETS)

LEGAL_MASK = np.zeros((NUM_INFOSETS, NUM_ACTIONS), dtype=bool)
INFO_PLAYER = np.zeros(NUM_INFOSETS, dtype=np.int64)
for i, (nid, r, b) in enumerate(INFOSETS):
    LEGAL_MASK[i, list(TREE[nid].legal)] = True
    INFO_PLAYER[i] = TREE[nid].player


def info_index(node_id: int, deal, player: int) -> int:
    node = TREE[node_id]
    board_slot = rank(deal[2]) + 1 if node.round == 1 else 0
    return int(INFO_INDEX[node_id, rank(deal[player]), board_slot])


MAX_ACTIONS_PER_ROUND = 4   # e.g. "crrc"


def infoset_features() -> np.ndarray:
    """Observation vector for every infoset (the policy's only input).

    [seat one-hot (2) | own rank (3) | board rank or none (4) |
     round-1 actions (4 slots x {call, raise}) | round-2 actions (same)]
    """
    dim = 2 + NUM_RANKS + (NUM_RANKS + 1) + 2 * MAX_ACTIONS_PER_ROUND * 2
    X = np.zeros((NUM_INFOSETS, dim), dtype=np.float32)
    for i, (nid, r, b) in enumerate(INFOSETS):
        node = TREE[nid]
        X[i, node.player] = 1
        X[i, 2 + r] = 1
        X[i, 5 + b] = 1
        for rnd in range(2):
            for k, ch in enumerate(node.history[rnd]):
                base = 9 + rnd * MAX_ACTIONS_PER_ROUND * 2 + k * 2
                X[i, base + (0 if ch == "c" else 1)] = 1
    return X


FEATURES = infoset_features()
FEATURE_DIM = FEATURES.shape[1]
