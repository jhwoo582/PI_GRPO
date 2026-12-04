"""Build the near-Nash CFR+ opponent table (run once, ~1 minute)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from open_spiel.python.algorithms import cfr  # noqa: E402

from leduc import evaluate, openspiel_bridge, opponents  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=500)
args = parser.parse_args()

g = openspiel_bridge.load_game()
solver = cfr.CFRPlusSolver(g)
for it in range(args.iters):
    solver.evaluate_and_update_policy()
table = openspiel_bridge.from_openspiel(solver.average_policy().to_tabular(), g)
opponents.CFR_PATH.parent.mkdir(exist_ok=True)
np.save(opponents.CFR_PATH, table)
print(f"saved {opponents.CFR_PATH}  exploitability={evaluate.exploitability(table):.4f}")
