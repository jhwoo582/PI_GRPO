"""Sample-efficiency metrics for results/match_<tag>, with seed-paired
comparisons against a reference method.

  * auc        mean chips/hand over evaluations up to --horizon decisions
  * to_target  decisions until the curve first reaches --target (budget if never)
  * final      chips/hand at the last evaluation
Differences vs the reference are paired by seed; 95% CI from the t distribution.

  python scripts/analyze_match.py --tag main --ref grpo --horizon 1000000 --target 2.0
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent


def load(tag):
    rows = []
    for f in glob.glob(str(ROOT / f"results/match_{tag}/*/log.csv")):
        method, seed = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)
        d = pd.read_csv(f)
        d["method"], d["seed"] = method, int(seed)
        rows.append(d)
    return pd.concat(rows)


def per_run(d, col, horizon, target, budget):
    d = d.sort_values("decisions")
    early = d[d.decisions <= horizon]
    hit = d[d[col] >= target]
    return pd.Series({"auc": early[col].mean(),
                      "to_target": hit.decisions.iloc[0] if len(hit) else budget,
                      "final": d[col].iloc[-1]})


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--ref", default="grpo")
    ap.add_argument("--col", default="train_pool")
    ap.add_argument("--horizon", type=float, default=1e6)
    ap.add_argument("--target", type=float, default=2.0)
    args = ap.parse_args()
    df = load(args.tag)
    budget = df.decisions.max()
    runs = df.groupby(["method", "seed"]).apply(
        lambda d: per_run(d, args.col, args.horizon, args.target, budget)).reset_index()

    rows = []
    ref = runs[runs.method == args.ref].set_index("seed")
    for m, r in runs.groupby("method"):
        r = r.set_index("seed")
        common = r.index.intersection(ref.index)
        row = {"method": m, "seeds": len(r)}
        for k in ("auc", "to_target", "final"):
            row[k] = r[k].mean()
            row[k + "_ci"] = ci(r[k])
            diff = r.loc[common, k] - ref.loc[common, k]
            row[k + "_vs_ref"] = diff.mean()
            row[k + "_vs_ref_ci"] = ci(diff)
        rows.append(row)
    out = pd.DataFrame(rows).set_index("method").sort_values("auc", ascending=False)
    pd.set_option("display.width", 250)
    print(f"[{args.col}] auc = mean over first {args.horizon / 1e6:.1f}M decisions; "
          f"to_target = decisions to reach {args.target}; differences paired by seed vs {args.ref}")
    print(out.round(3).to_string())
    path = ROOT / f"figures/metrics_{args.tag}_{args.col}.csv"
    path.parent.mkdir(exist_ok=True)
    out.round(4).to_csv(path)


if __name__ == "__main__":
    main()
