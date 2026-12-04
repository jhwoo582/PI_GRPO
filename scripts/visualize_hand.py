"""Render one hand of a trained policy as a 16:9 animation (GIF) and key
frames (PNG) for slides. Shows cards (opponent cards marked as PI), board,
pot, every action, the policy's action probabilities, and the running
CV-GRPO luck terms.

By default it searches for an "instructive" hand: it reaches showdown over
several streets and the luck is large enough that the realised result and
the luck-adjusted result have opposite signs.

  python scripts/visualize_hand.py --policy results/match_main/B_s0/policy.pt --opponent calling_station
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import PillowWriter  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from holdem import game as hg  # noqa: E402
from holdem import match, rl  # noqa: E402

RANKS, SUITS = "23456789TJQKA", "♣♦♥♠"
ACT = {0: "Fold", 1: "Check / Call", 2: "Bet / Raise"}
STREET = ["Preflop", "Flop", "Turn", "River"]
FELT, FELT_EDGE, INK, MUTED = "#1f5f3f", "#174a31", "#f4f4f0", "#b9c8bd"
LEARNER_C, OPP_C, LUCK_POS, LUCK_NEG = "#5fb4ff", "#f2a65a", "#00b894", "#ec4647"
LABELS = {"calling_station": "calling station", "maniac": "maniac", "rock": "rock",
          "tag": "tight-aggressive", "lag": "loose-aggressive", "nit": "nit",
          "loose_passive": "loose-passive"}


# ---- play one match and record events ------------------------------------------
def play_match(pol, opp, n_hands, rnd):
    deals = [hg.random_deal(rnd) for _ in range(n_hands)]
    stats = match.OppStats()
    hands = []
    for k in range(n_hands):
        deal, seat = deals[k], k & 1
        me = deal[2 * seat: 2 * seat + 2]
        op = deal[2 * (1 - seat): 2 * (1 - seat) + 2]
        g = hg.Game(deal)
        eq = match.equity(me, op, [], rnd)
        events = [dict(kind="deal", g=g.clone(), eq=eq, luck=3 * (eq - 0.5))]
        while not g.done:
            if g.player == seat:
                x = match.learner_obs(pol, g, seat, stats, k, n_hands)
                with torch.no_grad():
                    p = pol.log_probs(torch.from_numpy(x[None]), torch.tensor([g.legal_mask()])).exp()[0].numpy()
                a = match._sample(p.tolist(), rnd)
                luck = 0.0
            else:
                p = np.array(match.opp_probs(opp, g))
                a = match._sample(p.tolist(), rnd)
                vals = []
                for x_ in range(3):
                    if p[x_] > 0:
                        g2 = g.clone()
                        g2.step(x_)
                        vals.append(match._allin_value(g2, eq, seat))
                    else:
                        vals.append(0.0)
                luck = vals[a] - float(np.dot(p, vals))
            actor = "learner" if g.player == seat else "opponent"
            street = g.round
            g.step(a)
            events.append(dict(kind="act", actor=actor, action=a, probs=p, luck=luck, g=g.clone()))
            if not g.done and g.round != street:
                new = match.equity(me, op, deal[4: 4 + hg.BOARD_VISIBLE[g.round]], rnd)
                events.append(dict(kind="street", g=g.clone(), eq=new,
                                   luck=(g.contrib[0] + g.contrib[1]) * (new - eq)))
                eq = new
        r = g.payoff(seat)
        hands.append(dict(k=k, seat=seat, deal=deal, events=events, reward=r,
                          luck=sum(e["luck"] for e in events), showdown=g.folder < 0,
                          streets=g.round, final=g))
        stats.update(deal, g.history, seat)
    return hands


def instructive(h):
    return h["showdown"] and h["streets"] >= 3 and abs(h["luck"]) >= 4 and \
        np.sign(h["reward"]) != np.sign(h["reward"] - h["luck"]) and abs(h["reward"] - h["luck"]) >= 1.5


# ---- drawing --------------------------------------------------------------------------
def draw_card(ax, x, y, c, w=0.075, h=0.15, hidden=False, pi=False):
    if c is None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc="none", ec=MUTED, lw=1.2, ls="--", alpha=0.6))
        return
    if hidden:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc="#2d3f8f", ec="white", lw=1.5))
        return
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc="white", ec=OPP_C if pi else "#333333", lw=2.5 if pi else 1.0))
    red = hg.suit(c) in (1, 2)
    col = "#c0392b" if red else "#1b1b1b"
    ax.text(x + w / 2, y + h * 0.66, RANKS[hg.rank(c)], ha="center", va="center", fontsize=22,
            fontweight="bold", color=col)
    ax.text(x + w / 2, y + h * 0.28, SUITS[hg.suit(c)], ha="center", va="center", fontsize=22, color=col)


def render(ax, hand, upto, opp, policy_name):
    ax.clear()
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 0.9)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1.6, 0.9, color="#10251a", zorder=-3))
    ax.add_patch(Ellipse((0.5, 0.45), 0.95, 0.78, fc=FELT, ec=FELT_EDGE, lw=10, zorder=-2))

    ev = hand["events"][: upto + 1]
    g = ev[-1]["g"]
    seat, deal = hand["seat"], hand["deal"]
    me, op = deal[2 * seat: 2 * seat + 2], deal[2 * (1 - seat): 2 * (1 - seat) + 2]
    done = upto == len(hand["events"]) - 1

    # opponent (cards are privileged information)
    ax.text(0.5, 0.86, f"Opponent: {LABELS[opp]}  (type hidden from the policy)", ha="center",
            color=OPP_C, fontsize=12, fontweight="bold")
    for i, c in enumerate(op):
        draw_card(ax, 0.42 + i * 0.085, 0.66, c, pi=True)
    ax.text(0.5, 0.635, "PI: visible to the trainer, not to the policy", ha="center", color=OPP_C, fontsize=9)

    # board
    vis = hg.BOARD_VISIBLE[g.round] if not g.done or g.folder >= 0 else 5
    if g.done and g.folder < 0:
        vis = 5
    for i in range(5):
        draw_card(ax, 0.29 + i * 0.085, 0.39, deal[4 + i] if i < vis else None)
    ax.text(0.5, 0.355, f"{STREET[min(g.round, 3)]}   ·   Pot {g.contrib[0] + g.contrib[1]}", ha="center",
            color=INK, fontsize=13, fontweight="bold")

    # learner
    for i, c in enumerate(me):
        draw_card(ax, 0.42 + i * 0.085, 0.12, c)
    ax.text(0.5, 0.075, f"Learner ({policy_name})  ·  {'small blind' if seat == 0 else 'big blind'}",
            ha="center", color=LEARNER_C, fontsize=12, fontweight="bold")

    # right panel: action log
    ax.text(1.0, 0.86, "Action log", color=INK, fontsize=13, fontweight="bold")
    y = 0.815
    for e in ev[-13:]:
        if e["kind"] == "deal":
            ax.text(1.0, y, "— Hole cards dealt", color=MUTED, fontsize=10)
            ax.text(1.55, y, f"luck {e['luck']:+.1f}", color=LUCK_POS if e["luck"] >= 0 else LUCK_NEG,
                    fontsize=10, ha="right")
        elif e["kind"] == "street":
            ax.text(1.0, y, f"— {STREET[e['g'].round]} dealt", color=MUTED, fontsize=10)
            ax.text(1.55, y, f"luck {e['luck']:+.1f}", color=LUCK_POS if e["luck"] >= 0 else LUCK_NEG,
                    fontsize=10.5, ha="right")
        else:
            c = LEARNER_C if e["actor"] == "learner" else OPP_C
            ax.text(1.0, y, f"{e['actor'].capitalize()}: {ACT[e['action']]}", color=c, fontsize=10)
            if e["actor"] == "opponent":
                ax.text(1.55, y, f"luck {e['luck']:+.1f}", color=LUCK_POS if e["luck"] >= 0 else LUCK_NEG,
                        fontsize=10.5, ha="right")
        y -= 0.031

    # policy probabilities at the last learner decision
    last = [e for e in ev if e["kind"] == "act" and e["actor"] == "learner"]
    ax.text(1.0, 0.4, "Policy at last learner decision", color=INK, fontsize=12, fontweight="bold")
    if last:
        p = last[-1]["probs"]
        for i in range(3):
            yy = 0.355 - i * 0.04
            ax.text(1.0, yy, ACT[i], color=MUTED, fontsize=10, va="center")
            ax.add_patch(plt.Rectangle((1.17, yy - 0.012), 0.22, 0.024, color="#2c4a39"))
            ax.add_patch(plt.Rectangle((1.17, yy - 0.012), 0.22 * p[i], 0.024,
                                       color=LEARNER_C if i == last[-1]["action"] else "#6f8f7c"))
            ax.text(1.41, yy, f"{p[i]:.2f}" + ("  ← sampled" if i == last[-1]["action"] else ""),
                    color=INK, fontsize=10, va="center")

    # luck panel
    run = sum(e["luck"] for e in ev)
    ax.text(1.0, 0.2, "CV-GRPO luck so far", color=INK, fontsize=12, fontweight="bold")
    ax.text(1.0, 0.155, f"{run:+.1f} chips", color=LUCK_POS if run >= 0 else LUCK_NEG, fontsize=16,
            fontweight="bold")
    if done:
        r = hand["reward"]
        ax.text(1.0, 0.095, f"Result {r:+.0f}  →  luck-adjusted {r - run:+.1f}", color=INK, fontsize=13,
                fontweight="bold")
        ax.text(1.0, 0.055, "GRPO trains on the result; CV-GRPO on the luck-adjusted value",
                color=MUTED, fontsize=9.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(ROOT / "results/match_main/B_s0/policy.pt"))
    ap.add_argument("--policy_name", default="CV-GRPO")
    ap.add_argument("--opponent", default="calling_station", choices=match.ALL_TYPES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--any", action="store_true", help="do not search for an instructive hand")
    ap.add_argument("--out", default=str(ROOT / "figures/hand_replay"))
    args = ap.parse_args()

    pol = match.load_policy(args.policy)
    rnd = random.Random(args.seed)
    hand = None
    for _ in range(300):
        hands = play_match(pol, args.opponent, 20, rnd)
        cands = hands if args.any else [h for h in hands if instructive(h)]
        if cands:
            hand = max(cands, key=lambda h: abs(h["reward"] - h["luck"]) + abs(h["luck"]))
            break
    assert hand is not None, "no instructive hand found"

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    writer = PillowWriter(fps=1)
    n = len(hand["events"])
    with writer.saving(fig, str(out) + ".gif", dpi=100):
        for i in range(n):
            render(ax, hand, i, args.opponent, args.policy_name)
            for _ in range(2 if i < n - 1 else 5):       # ~2 s per step, 5 s on the result
                writer.grab_frame()
    render(ax, hand, 0, args.opponent, args.policy_name)
    fig.savefig(str(out) + "_start.png", dpi=150)
    render(ax, hand, n - 1, args.opponent, args.policy_name)
    fig.savefig(str(out) + "_end.png", dpi=150)
    print(f"saved {out}.gif / _start.png / _end.png   hand {hand['k'] + 1} of the match, "
          f"result {hand['reward']:+.0f}, luck {hand['luck']:+.1f}")


if __name__ == "__main__":
    main()
