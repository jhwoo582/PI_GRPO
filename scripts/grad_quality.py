"""Gradient quality of each GRPO variant against the exact policy gradient.

For a fixed tabular policy, every method draws many batches with the same
decision budget. Each batch gives a gradient estimate on the logits:
    g = mean over trained decisions of adv * grad log pi(a | infoset).
We report
  * per-batch cosine to the exact gradient (what one update sees),
  * cosine of the averaged estimate (bias: ~1 means unbiased direction).

Example:
  python scripts/grad_quality.py --opponent rock --batches 200
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leduc import exact_grad, game, grpo, opponents  # noqa: E402

METHODS = {
    "M0 grpo": dict(method="grpo"),
    "M1 pi_group": dict(method="pi_group"),
    "M2 pi_branch": dict(method="pi_branch"),
    "M2-ctrl": dict(method="pi_branch", pi_noise=1.0),
}


def exact_logit_grad(table, opp):
    logits = torch.tensor(np.log(np.maximum(table, 1e-12)), requires_grad=True)
    mask = torch.from_numpy(game.LEGAL_MASK)
    p = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
    exact_grad.value(p, opp).backward()
    return logits.grad.numpy().ravel()


def batch_grad(batch, table):
    g = np.zeros_like(table)
    np.add.at(g, (batch.idx, batch.act), batch.adv)
    # minus adv * pi(.|i) for every sample (softmax score function)
    np.add.at(g, batch.idx, -batch.adv[:, None] * table[batch.idx])
    return (g * game.LEGAL_MASK).ravel() / max(len(batch.idx), 1)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="rock")
    ap.add_argument("--policy", default="", help="path to policy_table.npy (default uniform)")
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--decisions_per_update", type=int, default=4096)
    ap.add_argument("--n_hands", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    opp = opponents.get(args.opponent)
    if args.policy:
        table = np.load(args.policy)
    else:
        table = game.LEGAL_MASK / game.LEGAL_MASK.sum(1, keepdims=True)
    exact = exact_logit_grad(table, opp)
    ltab, otab = table.tolist(), opp.tolist()

    results = {}
    for name, kw in METHODS.items():
        rnd = random.Random(args.seed)
        cfg = grpo.Config(n_hands=args.n_hands, decisions_per_update=args.decisions_per_update, **kw)
        grads = np.stack([batch_grad(grpo.collect(cfg, ltab, otab, rnd), table)
                          for _ in range(args.batches)])
        mean = grads.mean(0)
        per_batch = [cos(g, exact) for g in grads]
        results[name] = {
            "per_batch_cos_mean": float(np.mean(per_batch)),
            "per_batch_cos_std": float(np.std(per_batch)),
            "mean_grad_cos": cos(mean, exact),
        }
        print(f"{name:14s} per-batch cos {np.mean(per_batch):.3f} ± {np.std(per_batch):.3f}   "
              f"averaged-gradient cos {cos(mean, exact):.3f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
