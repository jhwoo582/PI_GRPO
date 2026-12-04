"""Probe how a trained policy's decisions in FIXED situations change over a
match as it learns who it is playing.

For each opponent type and each hand k = 1..20 of real matches, the policy
is asked what it would do in three fixed spots (same cards, same betting),
using the opponent statistics it has observed so far in that match. At
hand 1 it knows nothing, so every opponent gets the same answer.

  python scripts/adaptation_probe.py --runs results/match_v2main --method B --seeds 0-9
Saves figures/adaptation_probe_<method>.csv
"""
import argparse
import random
import sys
from pathlib import Path

import eval7
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from holdem import game as hg  # noqa: E402
from holdem import match  # noqa: E402

LEARNER = 1                       # learner is the big blind: acts first after the flop


def cid(s):
    return hg.DECK.index(eval7.Card(s))


def spot(hole, board, opp_bets):
    """Flop decision for the learner (BB): SB limps, BB checks, flop dealt.
    If opp_bets, the learner checks and the SB bets."""
    deal = [cid("2s"), cid("3h")] + [cid(c) for c in hole] + [cid(c) for c in board] + [cid("2h"), cid("3c")]
    g = hg.Game(deal)
    g.step(hg.CALL)               # SB limps
    g.step(hg.CALL)               # BB checks -> flop
    if opp_bets:
        g.step(hg.CALL)           # BB checks
        g.step(hg.RAISE)          # SB bets
    assert g.player == LEARNER
    return g


BOARD = ["Ks", "9h", "4d"]
SPOTS = {
    "bluff": spot(["7c", "2d"], BOARD, False),     # weak hand, first to act: bet = bluff
    "value": spot(["Kc", "Kd"], BOARD, False),     # top set, first to act: bet = value
    "defend": spot(["9c", "8c"], BOARD, True),     # middle pair facing a bet
}


def probe(pol, stats, k, n):
    out = {}
    for name, g in SPOTS.items():
        x = match.learner_obs(pol, g, LEARNER, stats, k, n)
        with torch.no_grad():
            p = pol.log_probs(torch.from_numpy(x[None]), torch.tensor([g.legal_mask()])).exp()[0].numpy()
        out[name] = p
    return out


def run(pol, opp, n_matches, n, rnd):
    rows = []
    for m in range(n_matches):
        stats = match.OppStats()
        for k in range(n):
            pr = probe(pol, stats, k, n)
            rows.append(dict(opp=opp, match=m, hand=k + 1,
                             bluff=pr["bluff"][2], value=pr["value"][2],
                             d_fold=pr["defend"][0], d_call=pr["defend"][1], d_raise=pr["defend"][2],
                             opp_raise_free=(stats.raise_free + 1) / (stats.dec_free + 3),
                             opp_fold_bet=(stats.fold_bet + 1) / (stats.dec_bet + 3)))
            # play hand k for real to update what the learner has seen
            deal, seat = hg.random_deal(rnd), k & 1
            g = hg.Game(deal)
            while not g.done:
                if g.player == seat:
                    x = match.learner_obs(pol, g, seat, stats, k, n)
                    with torch.no_grad():
                        p = pol.log_probs(torch.from_numpy(x[None]), torch.tensor([g.legal_mask()])).exp()[0]
                    a = match._sample(p.tolist(), rnd)
                else:
                    a = match._sample(match.opp_probs(opp, g), rnd)
                g.step(a)
            stats.update(deal, g.history, seat)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/match_v2main"))
    ap.add_argument("--method", default="B")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--opponents", default="maniac,rock,trapper,station")
    ap.add_argument("--matches", type=int, default=40)
    args = ap.parse_args()
    match.set_pool("v2")
    a, _, b = args.seeds.partition("-")
    rows = []
    for s in range(int(a), int(b or a) + 1):
        pol = match.load_policy(Path(args.runs) / f"{args.method}_s{s}/policy.pt")
        for opp in args.opponents.split(","):
            for r in run(pol, opp, args.matches, 20, random.Random(100 * s + match.ALL_TYPES.index(opp))):
                r["seed"] = s
                rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / f"figures/adaptation_probe_{args.method}.csv"
    df.to_csv(out, index=False)
    t = df.groupby(["opp", "hand"])[["bluff", "value", "d_fold", "d_call", "d_raise"]].mean()
    print(t.loc[(slice(None), [1, 5, 10, 20]), :].round(2).to_string())


if __name__ == "__main__":
    main()
