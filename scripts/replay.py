"""Print a few hands of a trained policy against one opponent, with the
CV-GRPO luck terms for each hand.

  python scripts/replay.py --policy results/match_main/B_s0/policy.pt --opponent rock --hands 3
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from holdem import game as hg  # noqa: E402
from holdem import match, rl  # noqa: E402

RANKS, SUITS = "23456789TJQKA", "♣♦♥♠"
ACT = {0: "fold", 1: "check/call", 2: "bet/raise"}
STREET = ["preflop", "flop", "turn", "river"]


def card(c):
    return RANKS[hg.rank(c)] + SUITS[hg.suit(c)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--opponent", default="rock", choices=match.ALL_TYPES)
    ap.add_argument("--hands", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    pol = match.load_policy(args.policy)
    rnd = random.Random(args.seed)
    deals = [[hg.random_deal(rnd) for _ in range(args.hands)]]

    # replay each hand from the recorded deal and the same RNG stream
    rnd = random.Random(args.seed)
    stats = match.OppStats()
    total = 0.0
    for k in range(args.hands):
        deal, seat = deals[0][k], k & 1
        g = hg.Game(deal)
        print(f"\n=== hand {k + 1}  vs {args.opponent}  (learner = {'SB' if seat == 0 else 'BB'})")
        print(f"learner: {card(deal[2 * seat])} {card(deal[2 * seat + 1])}   "
              f"opponent [PI]: {card(deal[2 - 2 * seat])} {card(deal[3 - 2 * seat])}")
        street = -1
        while not g.done:
            if g.round != street:
                street = g.round
                board = " ".join(card(c) for c in g.board())
                print(f"  -- {STREET[street]} {board}  pot {sum(g.contrib)}")
            if g.player == seat:
                x = torch.from_numpy(match.learner_obs(pol, g, seat, stats, k, args.hands)[None])
                m = torch.tensor([g.legal_mask()])
                p = pol.log_probs(x, m).exp()[0].tolist()
                a = max(range(3), key=lambda i: p[i])
                probs = " ".join(f"{ACT[i]} {p[i]:.2f}" for i in range(3) if g.legal_mask()[i])
                print(f"     learner  -> {ACT[a]:10s} (policy: {probs})")
            else:
                a = match._sample(match.opp_probs(args.opponent, g), rnd)
                print(f"     opponent -> {ACT[a]}")
            g.step(a)
        r = g.payoff(seat)
        luck = match.hand_luck(g.deal, g.history, seat, args.opponent, random.Random(0))
        total += r
        how = "fold" if g.folder >= 0 else "showdown " + " ".join(card(c) for c in deal[4:9])
        print(f"  result: {how}  learner {r:+.0f} chips   luck {luck:+.1f}   luck-adjusted {r - luck:+.1f}")
        stats.update(g.deal, g.history, seat)
    print(f"\nmatch total: {total:+.0f} chips")


if __name__ == "__main__":
    main()
