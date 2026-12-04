"""Does PI luck correction (method B) reduce policy-gradient error?

Same fixed policy, SAME rollouts, correction on/off. The gradient estimate is
the plain on-policy one (no std normalisation, no clipping):

    g = (1/E) * sum_episodes sum_t grad log pi(a_t|o_t) * A_e,
    A_e = R'_e - mean_{other episodes in group} R'_j,   R' = R - luck

which is unbiased for the exact gradient of J (expected chips per hand,
both seats) whenever every luck term has zero conditional mean. We compare
each batch estimate with the exact gradient (leduc/exact_grad.py).

Value functions used to compute luck:
  exact   V(h) = exact expected chips under the current policies given every
          card dealt so far (Leduc is small enough to enumerate)
  allin   V(h) = equity * pot - own contribution (the Hold'em approximation)
  bad     3 x allin: a deliberately poor control variate (still unbiased)
Luck terms (as in AIVAT): dealing the private cards, revealing the board,
and every opponent action (opponent probabilities are PI).

  python scripts/leduc_luck_grad.py --batches 300
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leduc import evaluate, exact_grad, game, opponents  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N = len(game.DEALS)
DEAL_INDEX = {tuple(d): i for i, d in enumerate(game.DEALS.tolist())}
# deals that share the two private cards (differ only in the board card)
SAME_PRIVATE = {}
for i, d in enumerate(game.DEALS.tolist()):
    SAME_PRIVATE.setdefault((d[0], d[1]), []).append(i)
PRIV_GROUP = np.array([SAME_PRIVATE[(d[0], d[1])] for d in game.DEALS.tolist()])   # (120, 4)


# ---- value tables -----------------------------------------------------------------
def exact_values(learner, opp, seat):
    """V_full[node, deal]: expected chips for `seat` from node, all cards known."""
    V = np.zeros((len(game.TREE), N))

    def rec(nid):
        node = game.TREE[nid]
        if node.terminal:
            V[nid] = evaluate._payoff(nid, seat)
            return
        table = learner if node.player == seat else opp
        probs = table[evaluate._NODE_INFO[nid]]
        for a, c in node.children.items():
            rec(c)
            V[nid] += probs[:, a] * V[c]
    rec(game.ROOT)
    return V


def allin_values(seat, scale=1.0):
    """Equity * pot - own contribution, with the board averaged out in round 1
    of the tree for 'no-board' use (handled by pre_reveal)."""
    V = np.zeros((len(game.TREE), N))
    win = np.array([game.showdown_winner(*d) for d in game.DEALS.tolist()])
    eq = np.where(win == -1, 0.5, (win == seat).astype(float))         # board known
    for node in game.TREE:
        c = node.contrib
        if node.terminal == "fold":
            V[node.id] = evaluate._payoff(node.id, seat)
        else:
            V[node.id] = eq * (c[0] + c[1]) - c[seat]
    return scale * V


def no_board(V):
    """Value before the board is revealed: average over the 4 possible boards."""
    return V[:, PRIV_GROUP].mean(-1)


# ---- rollouts -------------------------------------------------------------------------
def rollout(deal_idx, seat, learner, opp, rnd):
    """Return (learner decisions [(infoset, action)], path [(node, action)], payoff)."""
    d = game.DEALS[deal_idx]
    nid, dec, path = game.ROOT, [], []
    while not game.TREE[nid].terminal:
        node = game.TREE[nid]
        ii = evaluate._NODE_INFO[nid][deal_idx]
        probs = (learner if node.player == seat else opp)[ii]
        a = rnd.choices(range(3), weights=probs)[0]
        if node.player == seat:
            dec.append((ii, a))
        path.append((nid, a))
        nid = node.children[a]
    return dec, path, float(evaluate._payoff(nid, seat)[deal_idx])


def luck(deal_idx, seat, path, sigma, Vf, Vn, root_mean):
    """Luck terms along one hand (AIVAT-style), returned as (chance, opponent).
    `sigma` is the opponent model used for the expectation; with the true
    opponent policy every term has zero conditional mean."""
    def pre(node_from, child):   # value of `child` before any board reveal
        return Vn[child, deal_idx] if game.TREE[node_from].round == 0 else Vf[child, deal_idx]

    ch = Vn[game.ROOT, deal_idx] - root_mean                          # private cards dealt
    op = 0.0
    for nid, a in path:
        node = game.TREE[nid]
        if node.player != seat:                                         # opponent action
            probs = sigma[evaluate._NODE_INFO[nid][deal_idx]]
            exp = sum(probs[x] * pre(nid, c) for x, c in node.children.items())
            op += pre(nid, node.children[a]) - exp
        c = node.children[a]
        if node.round == 0 and game.TREE[c].round == 1 and not game.TREE[c].terminal:
            ch += Vf[c, deal_idx] - Vn[c, deal_idx]                    # board revealed
    return ch, op


# name -> (value function, opponent model, self-calibrated coefficients)
CORRECTIONS = {
    "none": None,
    "exact": ("exact", "true", False),
    "allin": ("allin", "true", False),
    "bad (3x allin)": ("bad (3x allin)", "true", False),
    "allin, wrong opp model": ("allin", "avg", False),
    "allin, calibrated": ("allin", "true", True),
    "bad, calibrated": ("bad (3x allin)", "true", True),
    "allin, wrong opp model, calibrated": ("allin", "avg", True),
}


def fit_coefficients(R, L, lo=0.0, hi=2.0):
    """Least-squares c minimising Var(R - L @ c) (the self-calibration)."""
    L = L - L.mean(0)
    R = R - R.mean()
    C = L.T @ L
    c = np.ones(L.shape[1])
    idx = np.where(np.diag(C) > 1e-9)[0]
    if len(idx):
        c[idx] = np.clip(np.linalg.lstsq(C[np.ix_(idx, idx)], L[:, idx].T @ R, rcond=None)[0], lo, hi)
    return c


# ---- gradients ------------------------------------------------------------------------
def exact_logit_grad(table, opp):
    logits = torch.tensor(np.log(np.maximum(table, 1e-12)), requires_grad=True)
    mask = torch.from_numpy(game.LEGAL_MASK)
    exact_grad.value(torch.softmax(logits.masked_fill(~mask, -1e9), -1), opp).backward()
    return logits.grad.numpy()


def score_sum(dec, table):
    """sum_t grad_logits log pi(a_t | infoset_t) for one episode."""
    g = np.zeros_like(table)
    for ii, a in dec:
        g[ii, a] += 1.0
        g[ii] -= table[ii]
    return g * game.LEGAL_MASK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=300)
    ap.add_argument("--groups", type=int, default=64)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib_episodes", type=int, default=8000)
    ap.add_argument("--out", default=str(ROOT / "figures/leduc_luck_grad.json"))
    args = ap.parse_args()

    names = ["calling_station", "rock", "maniac"]
    # misspecified opponent model: the average policy of the three opponents
    sigma_avg = np.mean([opponents.get(n) for n in names], axis=0)
    results = []
    for opp_name in names:
        opp = opponents.get(opp_name)
        stages = {"untrained": evaluate.uniform_table(),
                  "mid (100k)": np.load(ROOT / f"results/leduc_ckpt/{opp_name}_100000/policy_table.npy"),
                  "trained (1M)": np.load(ROOT / f"results/leduc_ckpt/{opp_name}_1000000/policy_table.npy")}
        for stage, table in stages.items():
            exact = exact_logit_grad(table, opp)
            norm2 = (exact ** 2).sum()
            V = {}
            for seat in (0, 1):
                ve = exact_values(table, opp, seat)
                va = allin_values(seat)
                for name, Vf in (("exact", ve), ("allin", va), ("bad (3x allin)", 3 * va)):
                    Vn = no_board(Vf)
                    V[(name, seat)] = (Vf, Vn, Vn[game.ROOT].mean())
            sigmas = {"true": opp, "avg": sigma_avg}
            corrections = list(CORRECTIONS)
            # self-calibration: fit coefficients on separate rollouts of the same policy
            crnd = random.Random(args.seed + 999)
            calib_eps = []
            for _ in range(args.calib_episodes):
                seat = crnd.randrange(2)
                di = crnd.randrange(len(game.DEALS))
                _, path, R = rollout(di, seat, table, opp, crnd)
                calib_eps.append((di, seat, path, R))
            coef = {}
            for c, spec in CORRECTIONS.items():
                if spec and spec[2]:
                    Lc = np.array([luck(di, st, path, sigmas[spec[1]], *V[(spec[0], st)])
                                   for di, st, path, _ in calib_eps])
                    coef[c] = fit_coefficients(np.array([R for *_, R in calib_eps]), Lc)
            grads = {c: [] for c in corrections}
            rnd = random.Random(args.seed)
            for _ in range(args.batches):
                acc = {c: np.zeros_like(table) for c in corrections}
                E = 0
                for _ in range(args.groups):
                    seat = rnd.randrange(2)
                    own = rnd.randrange(game.NUM_CARDS)          # GRPO group: same first observation
                    eps = []
                    for _ in range(args.G):
                        rest = [c for c in range(game.NUM_CARDS) if c != own]
                        other, board = rnd.sample(rest, 2)
                        d = [0, 0, board]
                        d[seat], d[1 - seat] = own, other
                        di = DEAL_INDEX[tuple(d)]
                        dec, path, R = rollout(di, seat, table, opp, rnd)
                        eps.append((di, dec, path, R))
                    scores = [score_sum(dec, table) for _, dec, _, _ in eps]
                    for c in corrections:
                        spec = CORRECTIONS[c]
                        if spec is None:
                            Rp = np.array([R for *_, R in eps])
                        else:
                            k = coef.get(c, np.ones(2))
                            Rp = np.array([R - float(np.dot(k, luck(di, seat, path, sigmas[spec[1]], *V[(spec[0], seat)])))
                                           for di, _, path, R in eps])
                        A = (Rp - Rp.mean()) * args.G / (args.G - 1)
                        for s, a in zip(scores, A):
                            acc[c] += a * s
                    E += args.G
                for c in corrections:
                    grads[c].append(acc[c] / E)
            for c in corrections:
                G = np.stack(grads[c]).reshape(args.batches, -1)
                ex = exact.ravel()
                mean = G.mean(0)
                mse = ((G - ex) ** 2).sum(1).mean() / norm2
                bias = ((mean - ex) ** 2).sum() / norm2
                cosv = [float(g @ ex / (np.linalg.norm(g) * np.linalg.norm(ex) + 1e-12)) for g in G]
                var = float(((G - mean) ** 2).sum(1).mean() / norm2)
                row = dict(opponent=opp_name, stage=stage, correction=c,
                           rel_mse=float(mse), rel_bias_sq=float(bias), rel_var=var,
                           bias_vs_noise=float(bias / (var / args.batches)), cos=float(np.mean(cosv)),
                           coef=[float(x) for x in coef.get(c, [1.0, 1.0])])
                results.append(row)
                print(f"{opp_name:15s} {stage:13s} {c:36s} relMSE {mse:8.3f}  bias/noise {row['bias_vs_noise']:6.2f}  "
                      f"cos {np.mean(cosv):.3f}  c={row['coef'][0]:.2f},{row['coef'][1]:.2f}", flush=True)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
