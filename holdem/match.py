"""Heads-up matches against an opponent whose style is hidden.

An episode is a match of n hands against ONE opponent drawn from a pool.
The learner is not told who the opponent is; it sees, besides the current
hand, simple statistics of what the opponent did earlier in the match.
Chips are paid after every hand (as in real poker); the goal is the match
total.

Privileged information (PI), available to the trainer only:
  * the opponent's identity (and therefore its action probabilities),
  * every card (both hands and future board cards).

Ways of using PI in the GRPO advantage (the policy never sees PI):
  group = "none"      vanilla GRPO: G matches, random opponents and cards
  group = "opp"       G matches against the same opponent (match on identity)
  group = "opp_deal"  + identical cards and seats in every match (A: matching)
  correct = "cards"   subtract card luck computed from PI equities (B)
  correct = "all"     + subtract opponent-action luck (B, full)
Credit: decisions of hand k get the reward-to-go from hand k, compared with
the group's reward-to-go at the same hand index.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import eval7
import numpy as np

from . import game as hg
from . import rl
from .game import BOARD_VISIBLE, Game

# ---- opponent pool -------------------------------------------------------------
def _by_strength(table):
    return lambda facing, s: table[s][0 if facing else 1]


RULES = dict(rl.RULES)
RULES.update({
    # tight-aggressive: folds weak hands, raises medium and strong ones
    "tag": _by_strength({"weak": ((0.7, 0.3, 0.0), (0.0, 0.8, 0.2)),
                         "medium": ((0.1, 0.5, 0.4), (0.0, 0.4, 0.6)),
                         "strong": ((0.0, 0.2, 0.8), (0.0, 0.1, 0.9))}),
    # loose-aggressive: bluffs a lot with weak hands
    "lag": _by_strength({"weak": ((0.3, 0.3, 0.4), (0.0, 0.4, 0.6)),
                         "medium": ((0.1, 0.4, 0.5), (0.0, 0.3, 0.7)),
                         "strong": ((0.0, 0.3, 0.7), (0.0, 0.2, 0.8))}),
    # punishes constant aggression: calls light, slow-plays and check-raises strong hands
    "trapper": _by_strength({"weak": ((0.4, 0.6, 0.0), (0.0, 1.0, 0.0)),
                             "medium": ((0.0, 0.9, 0.1), (0.0, 0.9, 0.1)),
                             "strong": ((0.0, 0.1, 0.9), (0.0, 0.8, 0.2))}),
    # never folds, never raises: bluffs never work
    "station": lambda facing, s: (0.0, 1.0, 0.0),
    # held-out styles (never trained against)
    "nit": _by_strength({"weak": ((0.95, 0.05, 0.0), (0.0, 1.0, 0.0)),
                         "medium": ((0.5, 0.5, 0.0), (0.0, 0.9, 0.1)),
                         "strong": ((0.0, 0.5, 0.5), (0.0, 0.5, 0.5))}),
    "loose_passive": _by_strength({"weak": ((0.2, 0.8, 0.0), (0.0, 0.95, 0.05)),
                                   "medium": ((0.05, 0.9, 0.05), (0.0, 0.9, 0.1)),
                                   "strong": ((0.0, 0.6, 0.4), (0.0, 0.6, 0.4))}),
})
# Every known opponent type, in a fixed order (used for the PI one-hot).
ALL_TYPES = ["calling_station", "maniac", "rock", "tag", "lag", "nit", "loose_passive",
             "trapper", "station"]
# Opponent pools: (training opponents, held-out opponents).
#   v1: a single aggressive strategy is close to the best response to every
#       opponent (adaptation gain ~0.2 chips/hand, scripts/strategy_matrix.py).
#   v2: mixes opponents that reward aggression with ones that punish it
#       (trapper, station), so the best response depends on the opponent.
POOLS = {
    "v1": (["calling_station", "maniac", "rock", "tag", "lag"], ["nit", "loose_passive"]),
    "v2": (["maniac", "rock", "lag", "trapper", "station"],
           ["calling_station", "tag", "nit", "loose_passive"]),
}
TRAIN_POOL, HELDOUT_POOL = POOLS["v1"]


def set_pool(name: str) -> None:
    global TRAIN_POOL, HELDOUT_POOL
    TRAIN_POOL, HELDOUT_POOL = POOLS[name]


def pool_types() -> list[str]:
    return TRAIN_POOL + HELDOUT_POOL


_USES_STRENGTH = {n: n not in ("calling_station", "maniac", "station") for n in RULES}


def opp_probs(name: str, g: Game) -> list[float]:
    """Action probabilities of opponent `name` at game state g (PI)."""
    mask = g.legal_mask()
    s = rl.strength(g, g.player) if _USES_STRENGTH[name] else ""
    w = [p * m for p, m in zip(RULES[name](mask[0], s), mask)]
    t = sum(w)
    return [x / t for x in w]


def _sample(probs, rnd) -> int:
    u, acc = rnd.random(), 0.0
    for a in range(3):
        acc += probs[a]
        if u < acc:
            return a
    return 1


# ---- what the learner sees about the opponent ---------------------------------
STATS_DIM = 6


class OppStats:
    """Public statistics of the opponent's play earlier in the match."""

    def __init__(self):
        self.dec_free = self.raise_free = 0      # opponent not facing a bet
        self.dec_bet = self.raise_bet = self.fold_bet = 0
        self.showdowns = self.bluffs = 0

    def features(self, k: int, n: int) -> np.ndarray:
        return np.array([
            k / n,
            (self.raise_free + 1) / (self.dec_free + 3),
            (self.raise_bet + 1) / (self.dec_bet + 3),
            (self.fold_bet + 1) / (self.dec_bet + 3),
            (self.bluffs + 0.5) / (self.showdowns + 2),
            min(1.0, (self.dec_free + self.dec_bet) / 30),
        ], dtype=np.float32)

    def update(self, deal, history, learner_seat: int) -> None:
        g = Game(deal)
        opp_raised = False
        for a in [a for r in history for a in r]:
            if g.player != learner_seat:
                if g.facing_bet():
                    self.dec_bet += 1
                    self.raise_bet += a == hg.RAISE
                    self.fold_bet += a == hg.FOLD
                else:
                    self.dec_free += 1
                    self.raise_free += a == hg.RAISE
                opp_raised |= a == hg.RAISE
            g.step(a)
        if g.folder < 0:                         # showdown: opponent cards revealed
            self.showdowns += 1
            self.bluffs += opp_raised and rl.strength(g, 1 - learner_seat) == "weak"


# ---- PI luck correction (B) -----------------------------------------------------
def equity(me, op, board, rnd, n_mc: int = 100) -> float:
    """Probability that `me` beats `op` at showdown given the known board.
    Exact for the turn and river, unbiased Monte Carlo before that."""
    known = set(me) | set(op) | set(board)
    rest = [c for c in range(hg.NUM_CARDS) if c not in known]
    need = 5 - len(board)
    if need == 0:
        runouts = [()]
    elif need == 1:
        runouts = [(c,) for c in rest]
    else:
        runouts = [rnd.sample(rest, need) for _ in range(n_mc)]
    M = [hg.DECK[c] for c in me]
    O = [hg.DECK[c] for c in op]
    B = [hg.DECK[c] for c in board]
    win = 0.0
    for extra in runouts:
        E = [hg.DECK[c] for c in extra]
        s1, s2 = eval7.evaluate(M + B + E), eval7.evaluate(O + B + E)
        win += 1.0 if s1 > s2 else (0.5 if s1 == s2 else 0.0)
    return win / len(runouts)


def _allin_value(g: Game, eq: float, seat: int) -> float:
    """Chips `seat` expects if no more betting happened (exact after a fold)."""
    if g.done and g.folder >= 0:
        return g.payoff(seat)
    return eq * (g.contrib[0] + g.contrib[1]) - g.contrib[seat]


def model_probs(opp: str, g: Game, model: str = "true") -> list[float]:
    """Opponent action probabilities used by the luck correction.
    "true": the opponent's actual policy (PI, available with known bots or self-play).
    "pool_avg": the average policy of the training pool, i.e. the opponent's
    identity is unknown (a misspecified opponent model)."""
    if model == "true":
        return opp_probs(opp, g)
    ps = np.mean([opp_probs(t, g) for t in TRAIN_POOL], axis=0)
    return list(ps / ps.sum())


def hand_luck_split(deal, history, seat: int, opp: str, rnd, include_opp: bool = True,
                    model: str = "true") -> tuple[float, float]:
    """Luck terms of one hand, returned as (chance luck, opponent-action luck).
       chance luck   = all-in value after a card - its expectation over cards
       opponent luck = value after the opponent's action - its expectation
                       under the modelled opponent action probabilities.
    Each term has zero conditional mean when the model is the true policy."""
    me, op = deal[2 * seat: 2 * seat + 2], deal[2 * (1 - seat): 2 * (1 - seat) + 2]
    g = Game(deal)
    eq = equity(me, op, [], rnd)
    luck_ch, luck_op = 3 * (eq - 0.5), 0.0     # dealing the hole cards (pot 3)
    for a in [a for r in history for a in r]:
        if include_opp and g.player != seat:
            probs = model_probs(opp, g, model)
            vals = [0.0, 0.0, 0.0]
            for x in range(3):
                if probs[x] > 0:
                    g2 = g.clone()
                    g2.step(x)
                    vals[x] = _allin_value(g2, eq, seat)
            luck_op += vals[a] - sum(p * v for p, v in zip(probs, vals))
        street = g.round
        g.step(a)
        if not g.done and g.round != street:  # a new board card (or flop) is dealt
            eq_new = equity(me, op, deal[4: 4 + BOARD_VISIBLE[g.round]], rnd)
            luck_ch += (g.contrib[0] + g.contrib[1]) * (eq_new - eq)
            eq = eq_new
    return luck_ch, luck_op


def hand_luck(deal, history, seat: int, opp: str, rnd, include_opp: bool = True,
              model: str = "true") -> float:
    """Total luck of one hand (see hand_luck_split)."""
    return sum(hand_luck_split(deal, history, seat, opp, rnd, include_opp, model))


# ---- PI block for the PI-input baseline -------------------------------------------
PI_DIM = rl.PI_DIM + len(ALL_TYPES)
INPUT_DIM = hg.FEATURE_DIM + PI_DIM + STATS_DIM
_NO_PI = np.zeros(PI_DIM, dtype=np.float32)


def pi_block(g: Game, seat: int, opp: str) -> np.ndarray:
    t = np.zeros(len(ALL_TYPES), dtype=np.float32)
    t[ALL_TYPES.index(opp)] = 1
    return np.concatenate((rl.pi_features(g, seat), t))


# ---- lockstep match play -----------------------------------------------------------
@dataclass
class MatchRollout:
    reward: np.ndarray        # (M, n) chips per hand for the learner
    luck: np.ndarray          # (M, n) PI luck per hand (0 if not computed)
    m_idx: np.ndarray         # per learner decision: match index
    k_idx: np.ndarray         # per learner decision: hand index
    obs: np.ndarray
    mask: np.ndarray
    act: np.ndarray
    logp: np.ndarray
    decisions: int
    luck_ch: np.ndarray = None   # (M, n) chance part of the luck
    luck_op: np.ndarray = None   # (M, n) opponent-action part of the luck


def play_matches(policy, opps, deals, seat0, rnd, *, record=True, greedy=False,
                 pi_keep=0.0, luck=None, opp_model="true") -> MatchRollout:
    """Play M matches of n hands in lockstep. `luck` in {None, "cards", "all"}."""
    import torch

    M, n = len(opps), len(deals[0])
    no_pi = np.zeros(getattr(policy, "pi_pad", PI_DIM), dtype=np.float32)
    stats = [OppStats() for _ in range(M)]
    reward, lk_ch, lk_op = np.zeros((M, n)), np.zeros((M, n)), np.zeros((M, n))
    m_l, k_l, obs_l, mask_l, act_l, logp_l = [], [], [], [], [], []
    decisions = 0
    for k in range(n):
        games = [Game(deals[m][k]) for m in range(M)]
        seats = [seat0[m] ^ (k & 1) for m in range(M)]
        ctx = [np.concatenate((pi_block(games[m], seats[m], opps[m])
                               if pi_keep > 0 and rnd.random() < pi_keep else no_pi,
                               stats[m].features(k, n))) for m in range(M)]
        active = list(range(M))
        while active:
            mine = [m for m in active if games[m].player == seats[m]]
            for m in active:
                if games[m].player != seats[m]:
                    games[m].step(_sample(opp_probs(opps[m], games[m]), rnd))
                    decisions += 1
            if mine:
                obs = np.stack([np.concatenate((hg.features(games[m], seats[m]), ctx[m])) for m in mine])
                mask = np.array([games[m].legal_mask() for m in mine], dtype=bool)
                with torch.no_grad():
                    lp = policy.log_probs(torch.from_numpy(obs), torch.from_numpy(mask)).numpy()
                if greedy:
                    acts = lp.argmax(1)
                else:
                    u = np.array([rnd.random() for _ in mine])[:, None]
                    acts = (u > np.cumsum(np.exp(lp), 1)).sum(1).clip(0, 2)
                    acts = np.where(mask[np.arange(len(mine)), acts], acts, 1)
                for j, m in enumerate(mine):
                    games[m].step(int(acts[j]))
                    decisions += 1
                if record:
                    m_l.append(np.array(mine))
                    k_l.append(np.full(len(mine), k))
                    obs_l.append(obs)
                    mask_l.append(mask)
                    act_l.append(acts)
                    logp_l.append(lp[np.arange(len(mine)), acts])
            active = [m for m in active if not games[m].done]
        for m in range(M):
            g = games[m]
            reward[m, k] = g.payoff(seats[m])
            if luck:
                lk_ch[m, k], lk_op[m, k] = hand_luck_split(
                    g.deal, g.history, seats[m], opps[m], rnd, include_opp=(luck == "all"), model=opp_model)
            stats[m].update(g.deal, g.history, seats[m])

    cat = (lambda xs, d, t: np.concatenate(xs).astype(t) if xs else np.zeros((0, *d), dtype=t))
    return MatchRollout(reward, lk_ch + lk_op, cat(m_l, (), np.int64), cat(k_l, (), np.int64),
                        cat(obs_l, (INPUT_DIM,), np.float32), cat(mask_l, (3,), bool),
                        cat(act_l, (), np.int64), cat(logp_l, (), np.float32), decisions,
                        lk_ch, lk_op)


# ---- GRPO batch -----------------------------------------------------------------
def make_groups(group: str, n_groups: int, G: int, n: int, rnd):
    opps, deals, seat0, gid = [], [], [], []
    for gi in range(n_groups):
        z = rnd.choice(TRAIN_POOL)
        shared = [hg.random_deal(rnd) for _ in range(n)]
        s0 = rnd.randrange(2)
        for _ in range(G):
            opps.append(z if group in ("opp", "opp_deal") else rnd.choice(TRAIN_POOL))
            deals.append(shared if group == "opp_deal" else [hg.random_deal(rnd) for _ in range(n)])
            seat0.append(s0 if group == "opp_deal" else rnd.randrange(2))
            gid.append(gi)
    return opps, deals, seat0, np.array(gid)


def advantages(reward, luck, gid, credit: str = "rtg") -> np.ndarray:
    """Leave-one-out group advantage per (match, hand)."""
    R = reward - luck
    if credit == "rtg":
        target = np.flip(np.cumsum(np.flip(R, 1), 1), 1)          # reward-to-go
    else:
        target = np.repeat(R.sum(1, keepdims=True), R.shape[1], 1)  # whole match
    A = np.zeros_like(target)
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        G = len(idx)
        A[idx] = (target[idx] - target[idx].mean(0, keepdims=True)) * G / (G - 1)
    return A


class Calibrator:
    """Self-calibrated control variate: r' = r - c_ch * luck_ch - c_op * luck_op.

    After every batch the coefficients are refit by least squares so that
    Var(r - c . luck) is minimal on that batch; the fit is applied to the NEXT
    batch, so the coefficients never depend on the data they correct. With
    exact luck terms the optimum is c = (1, 1); when the luck terms are noisy
    (poor value function) or biased (wrong opponent model) the coefficients
    shrink and the correction can no longer increase the variance much."""

    def __init__(self, smooth: float = 0.5, lo: float = 0.0, hi: float = 2.0):
        self.c = np.array([1.0, 1.0])
        self.smooth, self.lo, self.hi = smooth, lo, hi

    def luck(self, ro: MatchRollout) -> np.ndarray:
        return self.c[0] * ro.luck_ch + self.c[1] * ro.luck_op

    def update(self, ro: MatchRollout) -> None:
        L = np.stack([ro.luck_ch.ravel(), ro.luck_op.ravel()], 1)
        r = ro.reward.ravel()
        L = L - L.mean(0)
        r = r - r.mean()
        C = L.T @ L
        active = np.diag(C) > 1e-9                     # e.g. no opponent luck term
        c_new = self.c.copy()
        if active.any():
            idx = np.where(active)[0]
            sol = np.linalg.lstsq(C[np.ix_(idx, idx)], L[:, idx].T @ r, rcond=None)[0]
            c_new[idx] = np.clip(sol, self.lo, self.hi)
        self.c = self.smooth * self.c + (1 - self.smooth) * c_new


def collect(policy, rnd, *, group="none", correct="none", credit="rtg", n_groups=16, G=4,
            n_hands=20, pi_keep=0.0, opp_model="true", calib: "Calibrator | None" = None):
    opps, deals, seat0, gid = make_groups(group, n_groups, G, n_hands, rnd)
    ro = play_matches(policy, opps, deals, seat0, rnd, pi_keep=pi_keep,
                      luck=None if correct == "none" else correct, opp_model=opp_model)
    luck = ro.luck if calib is None or correct == "none" else calib.luck(ro)
    if calib is not None and correct != "none":
        calib.update(ro)                               # used from the next batch on
    A = advantages(ro.reward, luck, gid, credit)
    adv = A[ro.m_idx, ro.k_idx]
    return rl.Batch(ro.obs, ro.mask, ro.act, ro.logp, adv, ro.decisions), ro


# ---- evaluation -----------------------------------------------------------------------
def evaluate(policy, types=None, n_matches=50, n_hands=20, seed=777) -> dict:
    """Duplicate evaluation per opponent type: every match is replayed with
    seats swapped on the same cards. No PI is shown. Returns chips per hand."""
    out = {}
    for t in types or pool_types():
        rnd = random.Random(seed + ALL_TYPES.index(t))
        deals = [[hg.random_deal(rnd) for _ in range(n_hands)] for _ in range(n_matches)]
        res = []
        for s0 in (0, 1):
            ro = play_matches(policy, [t] * n_matches, deals, [s0] * n_matches,
                              random.Random(seed + 100 + s0), record=False)
            res.append(ro.reward.mean(1))
        pair = 0.5 * (res[0] + res[1])
        out[t] = (float(pair.mean()), float(pair.std() / np.sqrt(n_matches)))
    return out


# ---- loading checkpoints trained with a different PI block size ------------------
def load_policy(path, hidden: int = 128):
    """Load a policy; its PI block is sized from the checkpoint so policies
    trained before opponent types were added still load."""
    import torch
    sd = torch.load(path)
    in_dim = sd["net.0.weight"].shape[1]
    pol = rl.Policy(hidden, in_dim=in_dim)
    pol.load_state_dict(sd)
    pol.pi_pad = in_dim - hg.FEATURE_DIM - STATS_DIM
    return pol


def learner_obs(pol, g: Game, seat: int, stats: "OppStats", k: int, n: int) -> np.ndarray:
    """Policy input without PI (as at evaluation time)."""
    pad = getattr(pol, "pi_pad", PI_DIM)
    return np.concatenate((hg.features(g, seat), np.zeros(pad, dtype=np.float32), stats.features(k, n)))
