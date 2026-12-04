"""Heads-up Limit Texas Hold'em (ACPC rules) with a fixed-deal (PI) API.

  * Seat 0 = small blind / button (posts 1), seat 1 = big blind (posts 2).
  * Four rounds: preflop, flop (3 board cards), turn (1), river (1).
    Bet size 2, 2, 4, 4. Max raises per round 3 preflop (the big blind is
    not a raise, so at most 4 bets), 4 afterwards.
  * Seat 0 acts first preflop, seat 1 acts first on later rounds.
  * Actions: 0 fold (only when facing a bet), 1 check/call, 2 bet/raise.
  * A deal is 9 cards: seat 0 hole (2), seat 1 hole (2), board (5).
    Fixing the deal = fixing all hidden information (PI).
"""
from __future__ import annotations

import eval7
import numpy as np

FOLD, CALL, RAISE = 0, 1, 2
BET_SIZE = (2, 2, 4, 4)
MAX_RAISES = (3, 4, 4, 4)
BOARD_VISIBLE = (0, 3, 4, 5)
FIRST_TO_ACT = (0, 1, 1, 1)
NUM_CARDS = 52

DECK = [eval7.Card(r + s) for r in "23456789TJQKA" for s in "cdhs"]   # id = rank*4 + suit


def rank(c: int) -> int:
    return c // 4


def suit(c: int) -> int:
    return c % 4


class Game:
    __slots__ = ("deal", "round", "contrib", "raises", "player", "n_in_round",
                 "done", "folder", "history")

    def __init__(self, deal):
        self.deal = deal                       # list of 9 card ids
        self.round = 0
        self.contrib = [1, 2]
        self.raises = 0                        # ACPC: blinds are not raises
        self.player = 0
        self.n_in_round = 0
        self.done = False
        self.folder = -1
        self.history = [[], [], [], []]

    def clone(self) -> "Game":
        g = Game.__new__(Game)
        g.deal = self.deal
        g.round, g.contrib, g.raises = self.round, list(self.contrib), self.raises
        g.player, g.n_in_round, g.done, g.folder = self.player, self.n_in_round, self.done, self.folder
        g.history = [list(h) for h in self.history]
        return g

    def hole(self, p: int):
        return self.deal[2 * p: 2 * p + 2]

    def board(self):
        return self.deal[4: 4 + BOARD_VISIBLE[self.round]]

    def facing_bet(self) -> bool:
        return self.contrib[self.player] < self.contrib[1 - self.player]

    def legal_mask(self):
        return (self.facing_bet(), True, self.raises < MAX_RAISES[self.round])

    def step(self, a: int) -> None:
        p, o = self.player, 1 - self.player
        self.history[self.round].append(a)
        if a == FOLD:
            self.done, self.folder = True, p
            return
        if a == RAISE:
            self.contrib[p] = self.contrib[o] + BET_SIZE[self.round]
            self.raises += 1
            self.n_in_round += 1
            self.player = o
            return
        # call / check
        self.contrib[p] = self.contrib[o]
        self.n_in_round += 1
        if self.n_in_round < 2:
            self.player = o
            return
        if self.round == 3:
            self.done = True
            return
        self.round += 1
        self.raises = 0
        self.n_in_round = 0
        self.player = FIRST_TO_ACT[self.round]

    def payoff(self, seat: int) -> float:
        """Chips won by `seat` at the end of the hand."""
        c = self.contrib
        if self.folder >= 0:
            return -c[seat] if self.folder == seat else c[1 - seat]
        board = [DECK[x] for x in self.deal[4:9]]
        s0 = eval7.evaluate([DECK[x] for x in self.deal[0:2]] + board)
        s1 = eval7.evaluate([DECK[x] for x in self.deal[2:4]] + board)
        if s0 == s1:
            return 0.0
        winner = 0 if s0 > s1 else 1
        return c[1 - seat] if winner == seat else -c[seat]


# ---- observation features (only what `player` can see) ---------------------
HAND_TYPES = ["High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush",
              "Full House", "Quads", "Straight Flush"]
_HT = {h: i for i, h in enumerate(HAND_TYPES)}
FEATURE_DIM = 52 + 52 + 4 + 9 + 1 + 4 + 2 + 1 + 4 + 1


def features(g: Game, p: int) -> np.ndarray:
    x = np.zeros(FEATURE_DIM, dtype=np.float32)
    hole = g.hole(p)
    board = g.board()
    x[hole[0]] = x[hole[1]] = 1
    for c in board:
        x[52 + c] = 1
    k = 104
    r0, r1 = sorted((rank(hole[0]), rank(hole[1])), reverse=True)
    x[k:k + 4] = (r0 == r1, suit(hole[0]) == suit(hole[1]), r0 / 12, r1 / 12)
    k += 4
    if board:
        ht = eval7.handtype(eval7.evaluate([DECK[c] for c in list(hole) + list(board)]))
        x[k + _HT[ht]] = 1
        # does the best hand use the hole cards? (board-only strength)
        if len(board) >= 5:
            bt = eval7.handtype(eval7.evaluate([DECK[c] for c in board]))
            x[k + 9] = _HT[bt] >= _HT[ht]
    k += 10
    x[k + g.round] = 1
    k += 4
    x[k + p] = 1
    k += 2
    x[k] = g.facing_bet()
    k += 1
    for r in range(4):
        x[k + r] = sum(1 for a in g.history[r] if a == RAISE) / 4
    k += 4
    x[k] = (g.contrib[0] + g.contrib[1]) / 48
    return x


def random_deal(rnd) -> list[int]:
    return rnd.sample(range(NUM_CARDS), 9)
