"""Project-page style animation: the same policy facing four opponents.
Reads figures/adaptation_probe_<method>.csv (scripts/adaptation_probe.py).

  python scripts/adaptation_gif.py --method B --label CV-GRPO
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import PillowWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OPPS = ["maniac", "rock", "trapper", "station"]
NAMES = {"maniac": "maniac", "rock": "rock", "trapper": "trapper", "station": "station"}
DESC = {"maniac": "bets and raises almost always", "rock": "folds weak hands, raises strong",
        "trapper": "calls light, check-raises strong", "station": "never folds, never raises"}
COL = {"maniac": "#f47230", "rock": "#257de0", "trapper": "#00b894", "station": "#6a4ce2"}
INK, MUTED, GRID = "#1d1d1f", "#6e6e73", "#e5e5ea"
SUITS = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}


def card(ax, x, y, s, w=0.032, h=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.006",
                                fc="white", ec="#c7c7cc", lw=1.0, transform=ax.transAxes))
    red = s[1] in "dh"
    ax.text(x + w / 2, y + h * 0.5, s[0].replace("T", "10") + SUITS[s[1]], ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#c0392b" if red else INK, transform=ax.transAxes)


ROWS = [
    ("bluff", "Weak hand, first to act", "P(bet) — a bluff", ["7c", "2d"]),
    ("value", "Strong hand, first to act", "P(bet) — for value", ["Kc", "Kd"]),
    ("defend", "Middle pair, facing a bet", "P(raise)", ["9c", "8c"]),
]
BOARD = ["Ks", "9h", "4d"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="B")
    ap.add_argument("--label", default="CV-GRPO")
    ap.add_argument("--out", default=str(ROOT / "figures/adaptation"))
    args = ap.parse_args()
    df = pd.read_csv(ROOT / f"figures/adaptation_probe_{args.method}.csv")
    df["defend"] = df.d_raise
    m = df.groupby(["opp", "hand"])[["bluff", "value", "defend"]].mean()
    n_seeds = df.seed.nunique()
    n_matches = df.groupby("seed").match.nunique().iloc[0]

    def val(opp, key, h):
        """Linear interpolation between hands for smooth motion."""
        lo, hi = int(np.floor(h)), int(np.ceil(h))
        a, b = m.loc[(opp, lo), key], m.loc[(opp, hi), key]
        return a + (b - a) * (h - lo)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.patch.set_facecolor("white")

    def frame(h):
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.04, 0.94, "Same policy, same cards, four opponents", fontsize=22, fontweight="bold",
                color=INK, transform=ax.transAxes)
        ax.text(0.04, 0.895, f"{args.label} never sees who it is playing. It reads the opponent's betting "
                f"during the 20-hand match and changes how often it bluffs.",
                fontsize=12, color=MUTED, transform=ax.transAxes)

        # ---- left: three fixed decision spots ---------------------------------------
        top = 0.79
        ax.text(0.04, top, "Fixed spots on the flop", fontsize=12.5, fontweight="bold", color=INK,
                transform=ax.transAxes)
        for i, c in enumerate(BOARD):
            card(ax, 0.235 + i * 0.036, top - 0.035, c)
        for r, (key, title, metric, hole) in enumerate(ROWS):
            y0 = top - 0.10 - r * 0.19
            for i, c in enumerate(hole):
                card(ax, 0.04 + i * 0.036, y0 - 0.075, c)
            ax.text(0.125, y0 - 0.02, title, fontsize=11.5, fontweight="bold", color=INK, transform=ax.transAxes)
            ax.text(0.125, y0 - 0.05, metric, fontsize=10, color=MUTED, transform=ax.transAxes)
            for j, o in enumerate(OPPS):
                yy = y0 - 0.085 - j * 0.024
                v = val(o, key, h)
                ax.add_patch(plt.Rectangle((0.125, yy), 0.3, 0.017, color="#f2f2f7", transform=ax.transAxes))
                ax.add_patch(plt.Rectangle((0.125, yy), 0.3 * v, 0.017, color=COL[o], transform=ax.transAxes))
                ax.text(0.432, yy + 0.008, f"{v:.2f}", fontsize=9.5, va="center", color=INK,
                        transform=ax.transAxes)
                if r == 0:
                    ax.text(0.47, yy + 0.008, NAMES[o], fontsize=9.5, va="center", color=COL[o],
                            fontweight="bold", transform=ax.transAxes)

        # ---- right: bluff probability over the match -------------------------------------
        ax2 = fig.add_axes([0.6, 0.2, 0.36, 0.56])
        hands = np.arange(1, 21)
        for o in OPPS:
            ys = [m.loc[(o, k), "bluff"] for k in hands]
            ax2.plot(hands, ys, color=COL[o], lw=1.2, alpha=0.18)
            upto = hands[hands <= h]
            xs = list(upto) + ([h] if h > upto[-1] else [])
            ax2.plot(xs, [val(o, "bluff", x) for x in xs], color=COL[o], lw=2.5)
            ax2.plot([h], [val(o, "bluff", h)], "o", color=COL[o], ms=8, mec="white", mew=2)
            if h >= 19.9:
                ax2.text(20.4, ys[-1], f"{NAMES[o]}", color=COL[o], fontsize=10, fontweight="bold",
                         va="center")
        ax2.set_xlim(1, 23.5)
        ax2.set_ylim(0.15, 0.7)
        ax2.set_xticks([1, 5, 10, 15, 20])
        ax2.set_xlabel("hand number in the match", color=MUTED)
        ax2.set_title("Bluff probability (weak hand, first to act)", fontsize=12, color=INK, loc="left")
        ax2.grid(color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax2.spines[s].set_color("#c7c7cc")
        ax2.tick_params(colors=MUTED)

        # ---- bottom: progress and caption ----------------------------------------------------
        k = int(round(h))
        ax.add_patch(plt.Rectangle((0.04, 0.07), 0.92, 0.007, color="#e5e5ea", transform=ax.transAxes))
        ax.add_patch(plt.Rectangle((0.04, 0.07), 0.92 * (h - 1) / 19, 0.007, color="#8e8e93", transform=ax.transAxes))
        msg = ("Hand 1: no information yet, every opponent gets the same answer" if k <= 1 else
               f"Hand {k} of 20: decided from {k - 1} hand{'s' if k > 2 else ''} of this opponent's play")
        ax.text(0.04, 0.1, msg, fontsize=12, color=INK, fontweight="bold", transform=ax.transAxes)
        ax.text(0.04, 0.025, f"Mean over {n_seeds} training seeds × {n_matches} matches per opponent. "
                "Board K♠ 9♥ 4♦, learner in the big blind. Heads-up limit hold'em, PI-GRPO project.",
                fontsize=9, color=MUTED, transform=ax.transAxes)

    out = Path(args.out)
    writer = PillowWriter(fps=10)
    steps = np.concatenate([np.full(15, 1.0), np.linspace(1, 20, 19 * 5 + 1), np.full(35, 20.0)])
    with writer.saving(fig, str(out) + ".gif", dpi=100):
        for h in steps:
            frame(h)
            writer.grab_frame()
    frame(1.0)
    fig.savefig(str(out) + "_hand1.png", dpi=150, facecolor="white")
    frame(20.0)
    fig.savefig(str(out) + "_hand20.png", dpi=150, facecolor="white")
    print("saved", str(out) + ".gif", "and _hand1.png / _hand20.png")


if __name__ == "__main__":
    main()
