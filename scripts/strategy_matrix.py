"""Does the opponent pool require adaptation? Play simple fixed strategies
against every opponent type and report chips per hand (duplicate deals).
If the best fixed strategy differs across opponents, and the best single
strategy is far below the per-opponent best, a good policy must identify
the opponent.

  python scripts/strategy_matrix.py --opponents calling_station,maniac,rock,trapper
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from holdem import game as hg  # noqa: E402
from holdem import match, rl  # noqa: E402

# learner strategies: (facing bet, not facing) probabilities by own strength
STRATS = {
    "always raise": {s: ((0, 0, 1), (0, 0, 1)) for s in ("weak", "medium", "strong")},
    "value only": {"weak": ((1, 0, 0), (0, 1, 0)), "medium": ((0, 1, 0), (0, 1, 0)),
                   "strong": ((0, 0, 1), (0, 0, 1))},
    "value + bluff": {"weak": ((1, 0, 0), (0, 0.5, 0.5)), "medium": ((0, 1, 0), (0, 0.5, 0.5)),
                      "strong": ((0, 0, 1), (0, 0, 1))},
    "bluff-catch": {"weak": ((0, 1, 0), (0, 1, 0)), "medium": ((0, 1, 0), (0, 1, 0)),
                    "strong": ((0, 0, 1), (0, 0, 1))},
    "tight": {"weak": ((1, 0, 0), (0, 1, 0)), "medium": ((0.5, 0.5, 0), (0, 1, 0)),
              "strong": ((0, 0.5, 0.5), (0, 0.5, 0.5))},
}


def act(table, g, rnd):
    mask = g.legal_mask()
    w = [p * m for p, m in zip(table[rl.strength(g, g.player)][0 if mask[0] else 1], mask)]
    if sum(w) == 0:
        return hg.CALL
    return match._sample([x / sum(w) for x in w], rnd)


def ev(strat, opp, n, seed=0):
    rnd = random.Random(seed)
    tot = []
    for _ in range(n):
        deal = hg.random_deal(rnd)
        pair = 0.0
        for seat in (0, 1):
            g = hg.Game(deal)
            while not g.done:
                a = act(STRATS[strat], g, rnd) if g.player == seat else match._sample(match.opp_probs(opp, g), rnd)
                g.step(a)
            pair += g.payoff(seat) / 2
        tot.append(pair)
    return np.mean(tot), 1.96 * np.std(tot) / np.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", default=",".join(match.ALL_TYPES))
    ap.add_argument("--hands", type=int, default=6000)
    args = ap.parse_args()
    opps = args.opponents.split(",")
    M = pd.DataFrame({o: {s: ev(s, o, args.hands)[0] for s in STRATS} for o in opps})
    print("chips per hand (rows: learner strategy, cols: opponent)")
    print(M.round(2).to_string())
    best_each = M.max(0)
    best_single = M.mean(1).max()
    print(f"\nbest strategy per opponent: {dict(M.idxmax(0))}")
    print(f"mean of per-opponent best: {best_each.mean():.2f}   best single strategy: "
          f"{M.mean(1).idxmax()} {best_single:.2f}   adaptation gap: {best_each.mean() - best_single:.2f}")


if __name__ == "__main__":
    main()
