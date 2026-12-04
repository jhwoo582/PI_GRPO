"""Batched rollouts, fixed opponents, GRPO groups and evaluation for Hold'em.

Many hands are played in lockstep so the policy network runs once per tick
on every hand where the learner is to act.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import game as hg
from .game import CALL, FOLD, RAISE, Game


# ---- fixed opponents ---------------------------------------------------------
def strength(g: Game, p: int) -> str:
    h = g.hole(p)
    if g.round == 0:
        r0, r1 = sorted((hg.rank(h[0]), hg.rank(h[1])), reverse=True)
        if (r0 == r1 and r0 >= 8) or (r0 == 12 and r1 >= 10):
            return "strong"
        if r0 == r1 or r0 == 12 or r1 >= 8 or (hg.suit(h[0]) == hg.suit(h[1]) and r0 - r1 == 1):
            return "medium"
        return "weak"
    ht = hg.eval7.handtype(hg.eval7.evaluate([hg.DECK[c] for c in list(h) + list(g.board())]))
    i = hg.HAND_TYPES.index(ht)
    return "strong" if i >= 2 else ("medium" if i == 1 else "weak")


RULES = {
    "calling_station": lambda facing, s: (0.05, 0.9, 0.05) if facing else (0.0, 0.9, 0.1),
    "maniac": lambda facing, s: (0.1, 0.3, 0.6) if facing else (0.0, 0.3, 0.7),
    "rock": lambda facing, s: {
        "weak": ((0.8, 0.2, 0.0), (0.0, 0.9, 0.1)),
        "medium": ((0.2, 0.7, 0.1), (0.0, 0.7, 0.3)),
        "strong": ((0.0, 0.3, 0.7), (0.0, 0.2, 0.8)),
    }[s][0 if facing else 1],
}


def opponent_action(name: str, g: Game, rnd: random.Random) -> int:
    mask = g.legal_mask()
    s = strength(g, g.player) if name == "rock" else ""
    w = [p * m for p, m in zip(RULES[name](mask[0], s), mask)]
    u = rnd.random() * sum(w)
    acc = 0.0
    for a in range(3):
        acc += w[a]
        if u < acc:
            return a
    return CALL


# ---- privileged input (used only by the pi_input baseline) ---------------------
# opponent hole cards (52) | full board incl. future cards (52) |
# showdown result from the learner's view: win / tie / lose (3) | PI-present flag (1)
PI_DIM = 52 + 52 + 3 + 1
INPUT_DIM = hg.FEATURE_DIM + PI_DIM


def pi_features(g: Game, p: int) -> np.ndarray:
    x = np.zeros(PI_DIM, dtype=np.float32)
    for c in g.hole(1 - p):
        x[c] = 1
    for c in g.deal[4:9]:
        x[52 + c] = 1
    board = [hg.DECK[c] for c in g.deal[4:9]]
    me = hg.eval7.evaluate([hg.DECK[c] for c in g.hole(p)] + board)
    op = hg.eval7.evaluate([hg.DECK[c] for c in g.hole(1 - p)] + board)
    x[104 + (0 if me > op else (1 if me == op else 2))] = 1
    x[107] = 1
    return x


_NO_PI = np.zeros(PI_DIM, dtype=np.float32)


# ---- policy -------------------------------------------------------------------
class Policy(nn.Module):
    """Same network for every method. The PI block of the input is all zeros
    except for the pi_input baseline during training."""

    def __init__(self, hidden: int = 128, in_dim: int = INPUT_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def log_probs(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.net(obs).masked_fill(~mask, -1e9), -1)


# ---- lockstep rollouts ----------------------------------------------------------
@dataclass
class Rollout:
    payoff: np.ndarray            # learner payoff per hand
    rec_hand: list                # per learner decision: hand index
    obs: np.ndarray
    mask: np.ndarray
    act: np.ndarray
    logp: np.ndarray
    decisions: int


def play(games: list[Game], seats: list[int], policy: Policy, opp: str, rnd: random.Random,
         record: bool = True, greedy: bool = False, pi_keep: float = 0.0) -> Rollout:
    """pi_keep = probability that a hand's learner sees the PI block."""
    rec_hand, obs_l, mask_l, act_l, logp_l = [], [], [], [], []
    decisions = 0
    pis = [pi_features(g, s) if pi_keep > 0 and rnd.random() < pi_keep else _NO_PI
           for g, s in zip(games, seats)]
    active = [i for i, g in enumerate(games) if not g.done]
    while active:
        mine = [i for i in active if games[i].player == seats[i]]
        for i in active:
            if games[i].player != seats[i]:
                games[i].step(opponent_action(opp, games[i], rnd))
                decisions += 1
        if mine:
            obs = np.stack([np.concatenate((hg.features(games[i], seats[i]), pis[i])) for i in mine])
            mask = np.array([games[i].legal_mask() for i in mine], dtype=bool)
            with torch.no_grad():
                lp = policy.log_probs(torch.from_numpy(obs), torch.from_numpy(mask)).numpy()
            p = np.exp(lp)
            if greedy:
                acts = p.argmax(1)
            else:
                u = np.array([rnd.random() for _ in mine])[:, None]
                acts = (u > np.cumsum(p, 1)).sum(1).clip(0, 2)
                acts = np.where(mask[np.arange(len(mine)), acts], acts, 1)
            for j, i in enumerate(mine):
                if games[i].done:
                    continue
                games[i].step(int(acts[j]))
                decisions += 1
            if record:
                rec_hand.extend(mine)
                obs_l.append(obs)
                mask_l.append(mask)
                act_l.append(acts)
                logp_l.append(lp[np.arange(len(mine)), acts])
        active = [i for i in active if not games[i].done]
    payoff = np.array([g.payoff(s) for g, s in zip(games, seats)])
    cat = (lambda xs, d: np.concatenate(xs) if xs else np.zeros((0, *d)))
    return Rollout(payoff, rec_hand, cat(obs_l, (INPUT_DIM,)), cat(mask_l, (3,)).astype(bool),
                   cat(act_l, ()).astype(np.int64), cat(logp_l, ()), decisions)


# ---- GRPO groups --------------------------------------------------------------
def make_groups(method: str, n_groups: int, G: int, rnd: random.Random):
    """Return deals and learner seats for n_groups x G hands."""
    deals, seats = [], []
    for _ in range(n_groups):
        seat = rnd.randrange(2)
        if method == "pi_group":
            d = hg.random_deal(rnd)
            group = [list(d) for _ in range(G)]
        elif method in ("grpo", "pi_input"):
            mine = rnd.sample(range(hg.NUM_CARDS), 2)
            group = []
            for _ in range(G):
                rest = rnd.sample([c for c in range(hg.NUM_CARDS) if c not in mine], 7)
                d = rest[:2] + rest[2:]                # opponent hole + board
                deal = (mine + d[:2] if seat == 0 else d[:2] + mine) + d[2:]
                group.append(deal)
        else:
            raise ValueError(method)
        deals += group
        seats += [seat] * G
    return deals, seats


@dataclass
class Batch:
    obs: np.ndarray
    mask: np.ndarray
    act: np.ndarray
    logp: np.ndarray
    adv: np.ndarray
    decisions: int


def collect(method: str, policy: Policy, opp: str, rnd: random.Random,
            n_groups: int, G: int, pi_keep: float = 0.0) -> Batch:
    deals, seats = make_groups(method, n_groups, G, rnd)
    ro = play([Game(d) for d in deals], seats, policy, opp, rnd,
              pi_keep=pi_keep if method == "pi_input" else 0.0)
    R = ro.payoff.reshape(n_groups, G)
    adv_hand = ((R - R.mean(1, keepdims=True)) * G / (G - 1)).ravel()
    adv = adv_hand[np.array(ro.rec_hand, dtype=np.int64)]
    return Batch(ro.obs, ro.mask, ro.act, ro.logp, adv, ro.decisions)


def update(policy, opt, b: Batch, epochs=4, clip=0.2, ent_coef=0.01, minibatch=4096):
    s = b.adv.std()
    adv = torch.from_numpy(b.adv / s if s > 0 else b.adv).float()
    obs, mask = torch.from_numpy(b.obs), torch.from_numpy(b.mask)
    act, old = torch.from_numpy(b.act), torch.from_numpy(b.logp).float()
    n = len(act)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, n, minibatch):
            idx = perm[k:k + minibatch]
            lp_all = policy.log_probs(obs[idx], mask[idx])
            lp = lp_all.gather(1, act[idx, None]).squeeze(1)
            ratio = torch.exp(lp - old[idx])
            surr = torch.minimum(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx])
            ent = -(lp_all.exp() * lp_all.clamp(min=-30)).sum(-1).mean()
            loss = -surr.mean() - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            opt.step()
    return float(ent.detach())


# ---- evaluation ---------------------------------------------------------------
def evaluate(policy: Policy, opp: str, n_deals: int = 5000, seed: int = 12345,
             with_pi: bool = False) -> tuple[float, float]:
    """Duplicate evaluation: every deal is played once from each seat.
    Deployment evaluation never shows PI (with_pi=False); with_pi=True is a
    diagnostic for the pi_input baseline. Returns (chips per hand, std err)."""
    rnd = random.Random(seed)
    deals = [hg.random_deal(rnd) for _ in range(n_deals)]
    games = [Game(d) for d in deals] + [Game(d) for d in deals]
    seats = [0] * n_deals + [1] * n_deals
    ro = play(games, seats, policy, opp, random.Random(seed + 1), record=False,
              pi_keep=1.0 if with_pi else 0.0)
    pair = 0.5 * (ro.payoff[:n_deals] + ro.payoff[n_deals:])
    return float(pair.mean()), float(pair.std() / np.sqrt(n_deals))
