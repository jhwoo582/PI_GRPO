"""Run train_match.py for several methods and seeds in parallel, then
summarise learning curves (mean and 95% CI over seeds).

  python scripts/sweep_match.py --methods grpo,A,B --seeds 0-2 --tag pilot -- --budget 3000000
Arguments after `--` go to train_match.py.
"""
import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def seeds_arg(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def summarise(df, col):
    g = df.groupby(["method", "k"])[col]
    t = pd.DataFrame({"mean": g.mean(), "ci95": 1.96 * g.std() / np.sqrt(g.count())})
    dec = df.groupby("k").decisions.mean().round(-4) / 1e6
    piv = t.reset_index().pivot(index="k", columns="method")
    piv.index = [f"{d:.1f}M" for d in dec.loc[piv.index]]
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--seeds", default="0-2", type=seeds_arg)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--label", default="", help="suffix added to run names (e.g. G2)")
    args, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]
    out = ROOT / "results" / f"match_{args.tag}"

    def run(job):
        m, s = job
        name = f"{m}{('_' + args.label) if args.label else ''}_s{s}"
        log = out / name / "log.csv"
        if not log.exists() or "--force" in extra:
            subprocess.run([sys.executable, str(ROOT / "scripts/train_match.py"), "--method", m,
                            "--seed", str(s), "--out", str(out), "--name", name,
                            *[e for e in extra if e != "--force"]],
                           check=True, capture_output=True)
        d = pd.read_csv(log)
        d["k"] = range(len(d))
        d["method"], d["seed"] = m + (f"[{args.label}]" if args.label else ""), s
        return d

    jobs = list(itertools.product(args.methods.split(","), args.seeds))
    with ThreadPoolExecutor(args.jobs) as ex:
        df = pd.concat(ex.map(run, jobs))
    pd.set_option("display.width", 250)
    for col in ("train_pool", "heldout"):
        print(f"\n=== {col}: chips per hand (mean | 95% CI over {len(args.seeds)} seeds)")
        print(summarise(df, col).round(3).to_string())


if __name__ == "__main__":
    main()
