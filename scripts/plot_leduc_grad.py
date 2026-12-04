"""Bar chart of the Leduc gradient error (scripts/leduc_luck_grad.py output).

  python scripts/plot_leduc_grad.py --json figures/leduc_luck_grad.json --out figures/leduc_luck_grad.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OPPONENTS = ["calling_station", "rock", "maniac"]
STAGES = ["untrained", "mid (100k)", "trained (1M)"]
SERIES = [  # (correction name in the json, legend label, colour)
    ("none", "no correction (GRPO)", "#9e9e9e"),
    ("bad (3x allin)", "B, bad V (3x all-in)", "#e8474a"),
    ("allin", "B, all-in V (Hold'em approx.)", "#f0a500"),
    ("exact", "B, exact V", "#00b894"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(ROOT / "figures/leduc_luck_grad.json"))
    ap.add_argument("--out", default=str(ROOT / "figures/leduc_luck_grad.png"))
    args = ap.parse_args()

    rows = json.loads(Path(args.json).read_text())
    err = {(r["opponent"], r["stage"], r["correction"]): r["rel_mse"] for r in rows}

    fig, axes = plt.subplots(1, len(OPPONENTS), figsize=(14, 4.4))
    x = np.arange(len(STAGES))
    w = 0.8 / len(SERIES)
    for ax, opp in zip(axes, OPPONENTS):
        for i, (key, label, color) in enumerate(SERIES):
            ys = [err.get((opp, s, key), np.nan) for s in STAGES]
            ax.bar(x + (i - (len(SERIES) - 1) / 2) * w, ys, w * 0.9, color=color, label=label)
        ax.set_yscale("log")
        ax.set_xticks(x, STAGES)
        ax.set_title(f"opponent: {opp}")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("gradient error  E||g - grad J||² / ||grad J||²  (log)")
    axes[-1].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("Leduc: same rollouts, luck correction on/off (unnormalised policy gradient vs exact gradient)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
