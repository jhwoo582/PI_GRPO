"""Quick pilot: final score and learning-curve area for each method."""
import itertools, subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
methods = {"M0 grpo": ["--method", "grpo"], "M1 pi_group": ["--method", "pi_group"],
           "M2 pi_branch": ["--method", "pi_branch"], "M2-ctrl": ["--method", "pi_branch", "--pi_noise", "1"]}
opps = sys.argv[1].split(",") if len(sys.argv) > 1 else ["calling_station", "maniac", "rock"]
hands = [int(h) for h in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1"])]
extra = sys.argv[3:]
seeds = range(3)
import hashlib
OUT = ROOT / "results/pilot" / hashlib.md5(" ".join(extra).encode()).hexdigest()[:8]
jobs = []
for (m, margs), o, h, s in itertools.product(methods.items(), opps, hands, seeds):
    name = f"{m.split()[0]}_{o}_h{h}_s{s}"
    cmd = [sys.executable, str(ROOT / "scripts/train.py"), *margs, "--opponent", o, "--n_hands", str(h),
           "--seed", str(s), "--out", str(OUT), "--name", name, *extra]
    jobs.append((m, o, h, s, name, cmd))
def run(j):
    subprocess.run(j[-1], check=True, capture_output=True)
    log = pd.read_csv(OUT / j[4] / "log.csv")
    return dict(method=j[0], opp=j[1], hands=j[2], seed=j[3], final=log.score.iloc[-1], auc=log.score.mean(),
                secs=log.seconds.iloc[-1])
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(run, jobs))
df = pd.DataFrame(rows)
print(df.groupby(["hands", "opp", "method"])[["final", "auc", "secs"]].agg(["mean", "std"]).round(3).to_string())
