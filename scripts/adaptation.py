"""How does a trained policy play against each opponent type, and does it
adapt as the match goes on? At hand 1 the learner has no information about
the opponent, so its play can only start to differ once the opponent
statistics fill in.

Records the policy's action probabilities (not sampled actions) at every
learner decision and averages them by context.

  python scripts/adaptation.py --runs results/match_v2main --method B --pool v2 --seeds 0-4
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from holdem import game as hg  # noqa: E402
from holdem import match, rl  # noqa: E402

LABELS = {"calling_station": "calling station", "maniac": "maniac", "rock": "rock",
          "tag": "tight-aggressive", "lag": "loose-aggressive", "nit": "nit",
          "loose_passive": "loose-passive", "trapper": "trapper", "station": "station"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def run(pol, opp, n_matches, n_hands, rnd):
    rows = []
    for _ in range(n_matches):
        stats = match.OppStats()
        for k in range(n_hands):
            deal, seat = hg.random_deal(rnd), k & 1
            g = hg.Game(deal)
            while not g.done:
                if g.player == seat:
                    x = match.learner_obs(pol, g, seat, stats, k, n_hands)
                    mask = g.legal_mask()
                    with torch.no_grad():
                        p = pol.log_probs(torch.from_numpy(x[None]), torch.tensor([mask])).exp()[0].numpy()
                    rows.append(dict(opp=opp, k=k, street=g.round, facing=mask[0],
                                     strength=rl.strength(g, seat), p_fold=p[0], p_call=p[1], p_raise=p[2]))
                    a = match._sample(p.tolist(), rnd)
                else:
                    a = match._sample(match.opp_probs(opp, g), rnd)
                g.step(a)
            stats.update(deal, g.history, seat)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results/match_main"))
    ap.add_argument("--method", default="B")
    ap.add_argument("--label", default="CV-GRPO")
    ap.add_argument("--pool", default="v1")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--matches", type=int, default=150)
    ap.add_argument("--lines", default="", help="opponents for the right panel (default: training pool)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    match.set_pool(args.pool)
    types = match.pool_types()
    out = args.out or str(ROOT / f"figures/adaptation_{args.pool}_{args.method}")
    a, _, b = args.seeds.partition("-")
    rows = []
    for s in range(int(a), int(b or a) + 1):
        pol = match.load_policy(Path(args.runs) / f"{args.method}_s{s}/policy.pt")
        for opp in types:
            for r in run(pol, opp, args.matches, 20, random.Random(1000 * s + match.ALL_TYPES.index(opp))):
                r["seed"] = s
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out + ".csv", index=False)

    metrics = {
        "Bet/raise\nwith weak hands": (df.strength == "weak", "p_raise"),
        "Bet/raise\nwith strong hands": (df.strength == "strong", "p_raise"),
        "Fold to a bet\nwith weak hands": (df.facing & (df.strength == "weak"), "p_fold"),
        "Fold to a bet\nwith medium hands": (df.facing & (df.strength == "medium"), "p_fold"),
    }
    late = df.k >= 10
    tab = pd.DataFrame({name: df[m & late].groupby("opp")[col].mean()
                        for name, (m, col) in metrics.items()}).loc[types]

    fig = plt.figure(figsize=(14, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1])
    ax = fig.add_subplot(gs[0])
    ax.imshow(tab.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(tab.columns, fontsize=9)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels([LABELS[o] + (" (held-out)" if o in match.HELDOUT_POOL else "") for o in tab.index],
                       fontsize=10)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.55 else "#1b1b1b")
    ax.set_title(f"{args.label}: action probability by opponent (hands 11-20)", fontsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax2 = fig.add_subplot(gs[1])
    show = args.lines.split(",") if args.lines else match.TRAIN_POOL
    m, col = metrics["Bet/raise\nwith weak hands"]
    df["pair"] = df.k // 2                     # SB + BB hand, removes the position zig-zag
    for o, c in zip(show, COLORS):
        d = df[m & (df.opp == o)]
        per_seed = d.groupby(["seed", "pair"])[col].mean().unstack(0)
        mu = per_seed.mean(axis=1)
        ci = 1.96 * per_seed.std(axis=1) / np.sqrt(per_seed.shape[1])
        x = 2 * mu.index + 1.5
        ax2.plot(x, mu.values, color=c, lw=2, label=LABELS[o])
        ax2.fill_between(x, mu - ci, mu + ci, color=c, alpha=0.15, lw=0)
    ax2.set_xlabel("hand number in the match (pairs of hands)")
    ax2.set_ylabel("P(bet/raise) with a weak hand")
    ax2.set_title("Adaptation within a match (mean ± 95% CI over seeds)", fontsize=11)
    ax2.set_xticks([1.5, 5.5, 9.5, 13.5, 17.5])
    ax2.set_xticklabels(["1-2", "5-6", "9-10", "13-14", "17-18"])
    ax2.grid(alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=160)
    print(tab.round(2).to_string())
    first = df[m & (df.k <= 1)].groupby("opp")[col].mean()
    lastk = df[m & (df.k >= 16)].groupby("opp")[col].mean()
    print("\nweak-hand bet/raise probability: hands 1-2 vs hands 17-20")
    print(pd.DataFrame({"hands 1-2": first, "hands 17-20": lastk}).loc[types].round(2).to_string())


if __name__ == "__main__":
    main()
