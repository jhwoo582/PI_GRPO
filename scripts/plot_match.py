"""Learning curves (mean and 95% CI over seeds) and a final-score table for
results/match_<tag>.

  python scripts/plot_match.py --tag main --methods grpo,A,B --out figures/match_main.png
"""
import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# fixed colour per method (categorical slots of the reference palette)
COLORS = {"grpo": "#257de0", "A": "#f47230", "B": "#00b894", "B_cards": "#f2a600",
          "AB": "#ee7fac", "opp": "#008a17", "pi_input": "#6a4ce2", "grpo_episode": "#ec4647"}
TITLES = {"main": ("Training opponents (v1, 5 styles)", "Held-out opponents (v1, 2 styles)"),
          "v2main": ("Training opponents (v2, 5 styles)", "Held-out opponents (v2, 4 styles)")}
LABELS = {"grpo": "GRPO", "grpo_episode": "GRPO (episode return)", "opp": "GRPO (same opponent)",
          "A": "SS-GRPO", "B_cards": "CV-GRPO (chance only)", "B": "CV-GRPO",
          "AB": "SS+CV-GRPO", "pi_input": "Oracle guiding"}


def load(tag):
    rows = []
    for f in glob.glob(str(ROOT / f"results/match_{tag}/*/log.csv")):
        name = os.path.basename(os.path.dirname(f))
        method, seed = name.rsplit("_s", 1)
        d = pd.read_csv(f)
        d["k"], d["method"], d["seed"] = range(len(d)), method, int(seed)
        rows.append(d)
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--methods", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    df = load(args.tag)
    methods = args.methods.split(",") if args.methods else sorted(df.method.unique())
    out = Path(args.out or ROOT / f"figures/match_{args.tag}.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, title in zip(axes, ["train_pool", "heldout"],
                              [TITLES.get(args.tag, ("Training opponents", "Held-out opponents"))[0], TITLES.get(args.tag, ("Training opponents", "Held-out opponents"))[1]]):
        for m in methods:
            d = df[df.method == m]
            g = d.groupby("k")
            x = g.decisions.mean() / 1e6
            mu = g[col].mean()
            ci = 1.96 * g[col].std() / np.sqrt(g[col].count())
            c = COLORS.get(m.split("[")[0].split("_G")[0], "#666666")
            ax.plot(x, mu, color=c, lw=2, label=LABELS.get(m, m))
            ax.fill_between(x, mu - ci, mu + ci, color=c, alpha=0.15, lw=0)
        ax.set_title(title)
        ax.set_xlabel("interactions (learner actions, millions)")
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].set_ylabel("chips per hand (duplicate, no PI)")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print("saved", out)

    last = df[df.k == df.groupby(["method", "seed"]).k.transform("max")]
    cols = ["train_pool", "heldout"] + [c for c in df.columns if c in
                                         ("calling_station", "maniac", "rock", "tag", "lag", "nit", "loose_passive")]
    tab = last.groupby("method")[cols].agg(["mean", lambda s: 1.96 * s.std() / np.sqrt(len(s))])
    tab.columns = [f"{a}_{'mean' if b == 'mean' else 'ci95'}" for a, b in tab.columns]
    tab = tab.loc[[m for m in methods if m in tab.index]]
    tab.round(3).to_csv(out.with_suffix(".csv"))
    print(tab[[c for c in tab.columns if c.startswith(("train_pool", "heldout"))]].round(3).to_string())


if __name__ == "__main__":
    main()
