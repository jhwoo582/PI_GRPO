"""Train GRPO on hidden-opponent heads-up Limit Hold'em matches.

Methods (the policy never sees PI at evaluation):
  grpo          vanilla GRPO: random opponents and cards in a group
  grpo_episode  vanilla GRPO with whole-match return for every decision
  opp           group shares the opponent (PI: identity)
  A             group shares opponent + all cards and seats (PI matching)
  B_cards       group shares opponent, card luck subtracted (PI correction)
  B             group shares opponent, card + opponent-action luck subtracted
  AB            A + B
  pi_input      PI shown as policy input, linearly removed over training

Example:
  python scripts/train_match.py --method B --seed 0
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from holdem import match, rl  # noqa: E402

METHODS = {
    "grpo": dict(group="none", correct="none", credit="rtg"),
    "grpo_episode": dict(group="none", correct="none", credit="episode"),
    "opp": dict(group="opp", correct="none", credit="rtg"),
    "A": dict(group="opp_deal", correct="none", credit="rtg"),
    "B_cards": dict(group="opp", correct="cards", credit="rtg"),
    "B": dict(group="opp", correct="all", credit="rtg"),
    "AB": dict(group="opp_deal", correct="all", credit="rtg"),
    # robustness to the opponent model (PI that is not available without known opponents)
    "B_cal": dict(group="opp", correct="all", credit="rtg", calibrate=True),
    "B_avg": dict(group="opp", correct="all", credit="rtg", opp_model="pool_avg"),
    "B_avg_cal": dict(group="opp", correct="all", credit="rtg", opp_model="pool_avg", calibrate=True),
    "pi_input": dict(group="none", correct="none", credit="rtg"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="B", choices=list(METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=3_000_000, help="total simulated decisions")
    p.add_argument("--n_hands", type=int, default=20)
    p.add_argument("--matches_per_update", type=int, default=64)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--ent_coef_end", type=float, default=None,
                   help="if set, the entropy coefficient decays linearly from ent_coef to this value")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--pi_anneal_frac", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=500_000)
    p.add_argument("--eval_matches", type=int, default=50)
    p.add_argument("--pool", default="v1", choices=list(match.POOLS),
                   help="opponent pool (v1: original, v2: adaptation required)")
    p.add_argument("--out", default="results/match")
    p.add_argument("--name", default="")
    args = p.parse_args()

    match.set_pool(args.pool)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rnd = random.Random(args.seed)
    cfg = METHODS[args.method]
    name = args.name or f"{args.method}_G{args.group_size}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), **cfg}, indent=2))

    calib = match.Calibrator() if cfg.get("calibrate") else None
    collect_kw = {k: v for k, v in cfg.items() if k != "calibrate"}
    policy = rl.Policy(args.hidden, in_dim=match.INPUT_DIM)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    f = open(out / "log.csv", "w", newline="")
    log = csv.writer(f)
    types = match.pool_types()
    log.writerow(["update", "decisions", "train_pool", "heldout", *types,
                  "adv_std", "entropy", "seconds", "c_chance", "c_opp"])

    def keep(dec):
        return max(0.0, 1.0 - dec / (args.pi_anneal_frac * args.budget)) if args.method == "pi_input" else 0.0

    n_groups = args.matches_per_update // args.group_size
    t0 = time.time()
    decisions, upd, next_eval, ent, adv_std = 0, 0, 0, float("nan"), float("nan")
    while True:
        if decisions >= next_eval or decisions >= args.budget:
            ev = match.evaluate(policy, n_matches=args.eval_matches, n_hands=args.n_hands)
            tr = np.mean([ev[t][0] for t in match.TRAIN_POOL])
            ho = np.mean([ev[t][0] for t in match.HELDOUT_POOL])
            log.writerow([upd, decisions, f"{tr:.4f}", f"{ho:.4f}", *[f"{ev[t][0]:.4f}" for t in types],
                          f"{adv_std:.3f}", f"{ent:.4f}", f"{time.time() - t0:.1f}",
                          *(f"{c:.3f}" for c in (calib.c if calib else (1.0, 1.0)))])
            f.flush()
            print(f"upd {upd:4d} dec {decisions:9d}  train-pool {tr:+.3f}  held-out {ho:+.3f}  "
                  f"ent {ent:.3f}  {time.time() - t0:6.1f}s", flush=True)
            next_eval += args.eval_every
        if decisions >= args.budget:
            break
        batch, _ = match.collect(policy, rnd, **collect_kw, calib=calib, n_groups=n_groups, G=args.group_size,
                                 n_hands=args.n_hands, pi_keep=keep(decisions))
        adv_std = float(batch.adv.std())
        beta = args.ent_coef if args.ent_coef_end is None else \
            args.ent_coef + (args.ent_coef_end - args.ent_coef) * min(1.0, decisions / args.budget)
        ent = rl.update(policy, opt, batch, epochs=args.epochs, ent_coef=beta)
        decisions += batch.decisions
        upd += 1
    torch.save(policy.state_dict(), out / "policy.pt")


if __name__ == "__main__":
    main()
