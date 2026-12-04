"""GRPO variants that differ only in how groups (and so advantages) are built.

  grpo      (M0)     group = G episodes that share the learner's first
                     observation (seat + first private card); every hidden
                     card is redrawn. Episode-level advantage.
  pi_group  (M1)     group = G episodes that share ALL hidden cards (PI).
                     Episode-level advantage.
  pi_branch (M2)     at every learner decision of a base episode, copy the
                     full state (hidden cards included) and play K branches.
                     Decision-level advantage for the branch's first action.
                     `pi_noise` = probability that a branch redraws the hidden
                     cards instead of using the true ones
                     (pi_noise=1 is the no-PI control, M2-ctrl).

The policy input is identical in all variants: it never sees hidden cards.
All rollouts (base episodes and branches) count toward the decision budget.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from . import game

# ---- flattened tree for fast pure-Python rollouts -------------------------
_CHILD = [[n.children.get(a, -1) for a in range(3)] for n in game.TREE]
_PLAYER = [n.player for n in game.TREE]
_ROUND = [n.round for n in game.TREE]
_LEGAL = [list(n.legal) for n in game.TREE]
_TERM = [0 if not n.terminal else (1 if n.terminal == "fold" else 2) for n in game.TREE]
_CONTRIB = [n.contrib for n in game.TREE]
_FOLDER = [n.folder for n in game.TREE]
_INFO = game.INFO_INDEX.tolist()


def _payoff_p0(node: int, deal) -> float:
    c0, c1 = _CONTRIB[node]
    if _TERM[node] == 1:
        return -c0 if _FOLDER[node] == 0 else c1
    w = game.showdown_winner(deal[0], deal[1], deal[2])
    return 0.0 if w == -1 else (c1 if w == 0 else -c0)


def play_hand(node, deal, seat, ltab, otab, rnd, rec=None, first_action=None):
    """Play one hand from `node` to the end.

    Returns (payoff to the learner at `seat`, number of decisions made).
    Learner decisions are appended to `rec` as (infoset, action, node).
    `first_action` forces the learner's action at `node` (unused by GRPO
    variants, kept for analysis)."""
    n = 0
    while not _TERM[node]:
        p = _PLAYER[node]
        slot = (deal[2] >> 1) + 1 if _ROUND[node] else 0
        ii = _INFO[node][deal[p] >> 1][slot]
        if first_action is not None and n == 0:
            a = first_action
        else:
            probs = (ltab if p == seat else otab)[ii]
            u = rnd.random()
            legal = _LEGAL[node]
            a = legal[-1]
            acc = 0.0
            for b in legal:
                acc += probs[b]
                if u < acc:
                    a = b
                    break
        if p == seat and rec is not None:
            rec.append((ii, a, node))
        node = _CHILD[node][a]
        n += 1
    v = _payoff_p0(node, deal)
    return (v if seat == 0 else -v), n


def _seat(seat0: int, hand: int) -> int:
    return seat0 ^ (hand & 1)


def random_deal(rnd) -> list[int]:
    return rnd.sample(range(game.NUM_CARDS), 3)


def deal_with_own_card(rnd, seat: int, card: int) -> list[int]:
    rest = [c for c in range(game.NUM_CARDS) if c != card]
    other, board = rnd.sample(rest, 2)
    deal = [0, 0, board]
    deal[seat], deal[1 - seat] = card, other
    return deal


def redraw_hidden(rnd, deal, seat: int, board_visible: bool) -> list[int]:
    """Redraw the cards the learner cannot see, keeping what it can see."""
    keep = {deal[seat]} | ({deal[2]} if board_visible else set())
    pool = [c for c in range(game.NUM_CARDS) if c not in keep]
    new = list(deal)
    if board_visible:
        new[1 - seat] = rnd.choice(pool)
    else:
        new[1 - seat], new[2] = rnd.sample(pool, 2)
    return new


def play_episode(deals, seat0, ltab, otab, rnd, rec=None, start_hand=0, start_node=game.ROOT):
    """Play hands start_hand.. of an episode. Returns (return, decisions).
    rec gets (hand, infoset, action, node) for every learner decision."""
    total, n = 0.0, 0
    for h in range(start_hand, len(deals)):
        hrec = [] if rec is not None else None
        node = start_node if h == start_hand else game.ROOT
        v, k = play_hand(node, deals[h], _seat(seat0, h), ltab, otab, rnd, hrec)
        total += v
        n += k
        if rec is not None:
            rec.extend((h, ii, a, nd) for ii, a, nd in hrec)
    return total, n


# ---- collectors -------------------------------------------------------------
@dataclass
class Config:
    method: str = "grpo"            # grpo | pi_group | pi_branch
    group_size: int = 8             # G for grpo / pi_group
    branch_k: int = 8               # K branches per decision for pi_branch
    pi_noise: float = 0.0           # pi_branch only; 1.0 = no-PI control
    max_branch_points: int = 0      # 0 = branch at every learner decision
    n_hands: int = 1                # hands per episode (reward only at the end)
    decisions_per_update: int = 4096


@dataclass
class Batch:
    idx: np.ndarray        # infoset of each trained decision
    act: np.ndarray        # action taken
    adv: np.ndarray        # leave-one-out group advantage (chips)
    group: np.ndarray      # group id (for per-group normalisation)
    gstd: np.ndarray       # std of returns in the sample's group
    decisions: int         # all decisions simulated for this batch
    zero_var_frac: float   # fraction of groups with identical returns


def _loo(returns: np.ndarray) -> np.ndarray:
    g = len(returns)
    return (returns - returns.mean()) * g / (g - 1)


def collect(cfg: Config, ltab, otab, rnd: random.Random) -> Batch:
    idx, act, adv, grp, gstd = [], [], [], [], []
    decisions, groups, zero_var = 0, 0, 0
    H = cfg.n_hands

    def add_group(samples, returns):
        nonlocal groups, zero_var
        r = np.asarray(returns, dtype=float)
        a = _loo(r)
        s = r.std()
        zero_var += s == 0
        for k, recs in samples:
            for ii, ac in recs:
                idx.append(ii); act.append(ac); adv.append(a[k]); grp.append(groups); gstd.append(s)
        groups += 1

    while decisions < cfg.decisions_per_update:
        seat0 = rnd.randrange(2)
        if cfg.method in ("grpo", "pi_group"):
            if cfg.method == "pi_group":
                shared = [random_deal(rnd) for _ in range(H)]
            else:
                card = rnd.randrange(game.NUM_CARDS)
            samples, returns = [], []
            for k in range(cfg.group_size):
                if cfg.method == "pi_group":
                    deals = shared
                else:
                    deals = [deal_with_own_card(rnd, seat0, card)] + [random_deal(rnd) for _ in range(H - 1)]
                rec = []
                R, n = play_episode(deals, seat0, ltab, otab, rnd, rec)
                decisions += n
                samples.append((k, [(ii, a) for _, ii, a, _ in rec]))
                returns.append(R)
            add_group(samples, returns)

        elif cfg.method == "pi_branch":
            deals = [random_deal(rnd) for _ in range(H)]
            rec = []
            _, n = play_episode(deals, seat0, ltab, otab, rnd, rec)
            decisions += n
            points = rec
            if cfg.max_branch_points and len(points) > cfg.max_branch_points:
                points = rnd.sample(points, cfg.max_branch_points)
            for h, ii, _, node in points:
                seat = _seat(seat0, h)
                samples, returns = [], []
                for k in range(cfg.branch_k):
                    bdeals = list(deals)
                    if rnd.random() < cfg.pi_noise:
                        # no PI: hidden cards of this hand and all later hands redrawn
                        bdeals[h] = redraw_hidden(rnd, deals[h], seat, _ROUND[node] == 1)
                        bdeals[h + 1:] = [random_deal(rnd) for _ in range(H - h - 1)]
                    brec = []
                    R, n = play_episode(bdeals, seat0, ltab, otab, rnd, brec,
                                        start_hand=h, start_node=node)
                    decisions += n
                    first = brec[0]
                    assert first[1] == ii      # same observation in every branch
                    samples.append((k, [(first[1], first[2])]))
                    returns.append(R)
                add_group(samples, returns)
        else:
            raise ValueError(cfg.method)

    return Batch(np.array(idx), np.array(act), np.array(adv, dtype=float), np.array(grp),
                 np.array(gstd, dtype=float), decisions, zero_var / max(groups, 1))


# ---- policy update ----------------------------------------------------------
@dataclass
class UpdateConfig:
    lr: float = 3e-3
    epochs: int = 4
    clip: float = 0.2
    ent_coef: float = 0.01
    adv_norm: str = "batch"        # batch | group | none


def normalise(batch: Batch, mode: str) -> np.ndarray:
    a = batch.adv
    if mode == "batch":
        s = a.std()
        return a / s if s > 0 else a
    if mode == "group":
        return np.where(batch.gstd > 0, a / np.maximum(batch.gstd, 1e-8), 0.0)
    return a


def update(policy, opt, batch: Batch, table: np.ndarray, ucfg: UpdateConfig) -> dict:
    if len(batch.idx) == 0:
        return {"loss": 0.0, "entropy": 0.0}
    idx = torch.from_numpy(batch.idx)
    act = torch.from_numpy(batch.act)
    adv = torch.from_numpy(normalise(batch, ucfg.adv_norm)).float()
    old = torch.from_numpy(np.log(table[batch.idx, batch.act])).float()
    for _ in range(ucfg.epochs):
        logp_all = policy.log_probs()
        lp = logp_all[idx, act]
        ratio = torch.exp(lp - old)
        surr = torch.minimum(ratio * adv, ratio.clamp(1 - ucfg.clip, 1 + ucfg.clip) * adv)
        p_all = logp_all.exp()
        ent = -(p_all * logp_all.clamp(min=-30)).sum(-1)[idx].mean()
        loss = -surr.mean() - ucfg.ent_coef * ent
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"loss": float(loss.detach()), "entropy": float(ent.detach())}
