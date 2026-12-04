"""Hold'em pilot: learning curves of each method over a few seeds.

  python scripts/pilot_holdem.py calling_station,rock 3 --budget 2000000 --eval_every 200000
"""
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/holdem_pilot"
VARIANTS = {
    "M0 grpo": ["--method", "grpo"],
    "M1 pi_group": ["--method", "pi_group"],
    "PI-input const": ["--method", "pi_input", "--pi_schedule", "const"],
    "PI-input anneal": ["--method", "pi_input", "--pi_schedule", "linear", "--pi_anneal_frac", "0.5"],
}
opps = sys.argv[1].split(",")
seeds = range(int(sys.argv[2]))
extra = sys.argv[3:]


def run(job):
    v, o, s = job
    name = f"{v.replace(' ', '_')}_{o}_s{s}"
    subprocess.run([sys.executable, str(ROOT / "scripts/train_holdem.py"), *VARIANTS[v], "--opponent", o,
                    "--seed", str(s), "--out", str(OUT), "--name", name, *extra],
                   check=True, capture_output=True)
    df = pd.read_csv(OUT / name / "log.csv")
    df["k"] = range(len(df))
    df["method"], df["opp"], df["seed"] = v, o, s
    return df


with ThreadPoolExecutor(8) as ex:
    df = pd.concat(ex.map(run, itertools.product(VARIANTS, opps, seeds)))
df["dec_k"] = (df.groupby("k").decisions.transform("mean") / 1000).round().astype(int)
for o in opps:
    t = df[df.opp == o].pivot_table(index="dec_k", columns="method", values="chips_per_hand",
                                    aggfunc=["mean", "std"]).round(3)
    print(f"\n=== {o} (chips/hand, mean and std over seeds)\n{t.to_string()}")
