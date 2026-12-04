"""Train one GRPO variant against one fixed opponent.

Example:
  python scripts/train.py --method pi_group --opponent rock --seed 0
"""
import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leduc import evaluate, grpo, opponents  # noqa: E402
from leduc import policy as policy_lib  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="grpo", choices=["grpo", "pi_group", "pi_branch"])
    p.add_argument("--opponent", default="calling_station", choices=list(opponents.OPPONENTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=2_000_000, help="total simulated decisions")
    p.add_argument("--decisions_per_update", type=int, default=4096)
    p.add_argument("--eval_every", type=int, default=50_000, help="decisions between evaluations")
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--branch_k", type=int, default=8)
    p.add_argument("--pi_noise", type=float, default=0.0)
    p.add_argument("--max_branch_points", type=int, default=0)
    p.add_argument("--n_hands", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.03, help="0.03 for tabular, ~3e-3 for mlp")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--adv_norm", default="batch", choices=["batch", "group", "none"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--policy", default="tabular", choices=["tabular", "mlp"])
    p.add_argument("--out", default="results/runs")
    p.add_argument("--name", default="")
    return p.parse_args()


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rnd = random.Random(args.seed)
    torch.set_num_threads(1)

    cfg = grpo.Config(method=args.method, group_size=args.group_size, branch_k=args.branch_k,
                      pi_noise=args.pi_noise, max_branch_points=args.max_branch_points,
                      n_hands=args.n_hands, decisions_per_update=args.decisions_per_update)
    ucfg = grpo.UpdateConfig(lr=args.lr, epochs=args.epochs, clip=args.clip,
                             ent_coef=args.ent_coef, adv_norm=args.adv_norm)

    name = args.name or f"{args.method}_{args.opponent}_h{args.n_hands}_s{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    opp = opponents.get(args.opponent)
    otab = opp.tolist()
    scorer = evaluate.Scorer(opp)
    policy = policy_lib.make(args.policy, args.hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=ucfg.lr)

    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["update", "decisions", "value", "score", "exploitability",
                     "entropy", "zero_var_frac", "samples", "seconds"])

    t0 = time.time()
    decisions, upd, next_eval = 0, 0, 0
    stats = {"entropy": float("nan")}
    zero_var, samples = float("nan"), 0
    while True:
        table = policy.table()
        if decisions >= next_eval or decisions >= args.budget:
            v, s = scorer(table)
            expl = evaluate.exploitability(table)
            writer.writerow([upd, decisions, f"{v:.5f}", f"{s:.5f}", f"{expl:.5f}",
                             f"{stats['entropy']:.4f}", f"{zero_var:.4f}", samples,
                             f"{time.time() - t0:.1f}"])
            log.flush()
            print(f"upd {upd:5d}  dec {decisions:9d}  value {v:+.3f}  score {s:.3f}  "
                  f"expl {expl:.3f}  {time.time() - t0:6.1f}s", flush=True)
            next_eval += args.eval_every
        if decisions >= args.budget:
            break
        batch = grpo.collect(cfg, table.tolist(), otab, rnd)
        stats = grpo.update(policy, opt, batch, table, ucfg)
        decisions += batch.decisions
        zero_var, samples = batch.zero_var_frac, len(batch.idx)
        upd += 1

    log.close()
    torch.save(policy.state_dict(), out / "policy.pt")
    np.save(out / "policy_table.npy", policy.table())
    summary = {"name": name, "final_value": v, "final_score": s, "final_exploitability": expl,
               "v_br": scorer.v_br, "v_uniform": scorer.v_uniform,
               "seconds": time.time() - t0, "updates": upd, "decisions": decisions}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
