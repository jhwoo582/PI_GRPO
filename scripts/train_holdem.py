"""Train a GRPO variant on heads-up Limit Hold'em against a fixed opponent.

Example:
  python scripts/train_holdem.py --method pi_group --opponent calling_station --seed 0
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
from holdem import rl  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="grpo", choices=["grpo", "pi_group", "pi_input"])
    p.add_argument("--opponent", default="calling_station", choices=list(rl.RULES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=3_000_000, help="total simulated decisions")
    p.add_argument("--groups", type=int, default=128, help="groups per update")
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--eval_every", type=int, default=500_000)
    p.add_argument("--eval_deals", type=int, default=5000)
    p.add_argument("--pi_schedule", default="linear", choices=["const", "linear"],
                   help="pi_input only: const = PI shown in every training hand; "
                        "linear = PI probability decays 1 -> 0 over pi_anneal_frac of the budget")
    p.add_argument("--pi_anneal_frac", type=float, default=0.5)
    p.add_argument("--out", default="results/holdem")
    p.add_argument("--name", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rnd = random.Random(args.seed)
    name = args.name or f"{args.method}_{args.opponent}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    policy = rl.Policy(args.hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    log = csv.writer(open(out / "log.csv", "w", newline=""))
    log.writerow(["update", "decisions", "chips_per_hand", "stderr", "chips_with_pi", "pi_keep",
                  "entropy", "seconds"])

    def pi_keep(dec):
        if args.method != "pi_input":
            return 0.0
        if args.pi_schedule == "const":
            return 1.0
        return max(0.0, 1.0 - dec / (args.pi_anneal_frac * args.budget))

    t0 = time.time()
    decisions, upd, next_eval, ent = 0, 0, 0, float("nan")
    while True:
        if decisions >= next_eval or decisions >= args.budget:
            v, se = rl.evaluate(policy, args.opponent, args.eval_deals)
            vpi = (rl.evaluate(policy, args.opponent, args.eval_deals, with_pi=True)[0]
                   if args.method == "pi_input" else float("nan"))
            log.writerow([upd, decisions, f"{v:.4f}", f"{se:.4f}", f"{vpi:.4f}", f"{pi_keep(decisions):.3f}",
                          f"{ent:.4f}", f"{time.time() - t0:.1f}"])
            print(f"upd {upd:4d} dec {decisions:9d}  chips/hand {v:+.3f} ± {1.96 * se:.3f}  "
                  f"with PI {vpi:+.3f}  keep {pi_keep(decisions):.2f}  ent {ent:.3f}  "
                  f"{time.time() - t0:6.1f}s", flush=True)
            next_eval += args.eval_every
        if decisions >= args.budget:
            break
        batch = rl.collect(args.method, policy, args.opponent, rnd, args.groups, args.group_size,
                           pi_keep=pi_keep(decisions))
        ent = rl.update(policy, opt, batch, epochs=args.epochs, ent_coef=args.ent_coef)
        decisions += batch.decisions
        upd += 1
    torch.save(policy.state_dict(), out / "policy.pt")


if __name__ == "__main__":
    main()
