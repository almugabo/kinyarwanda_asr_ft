"""Distribution of the iteration 03 loss per source, with the drop share/hours at each cut-off,
and how far the model's transcript is from the label on the 300 reviewed clips.

    python quality/plot_scores.py   -> <WORK_DIR>/score_distribution.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import REVIEW_DIR, WORK_DIR  # noqa: E402
from transcribe_clips import load_scores  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
NAMES = {"du": "Digital Umuganda (trained on)", "cv": "Common Voice (never seen)"}
CUTS = [0.10, 0.05, 0.02, 0.01]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
review = pd.concat(pd.read_csv(REVIEW_DIR / s / "manifest.tsv", sep="\t") for s in ("random", "flagged"))
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), gridspec_kw={"height_ratios": [1.1, 1]})
for col, src in enumerate(("du", "cv")):
    sc = load_scores(src)
    loss, hours = sc["loss_iter03"], sc["duration"].sum() / 3600
    ax = axes[0, col]
    bins = np.logspace(np.log10(0.01), np.log10(8), 120)
    ax.hist(loss.clip(0.01, 8), bins=bins, color=BLUE, edgecolor="#fcfcfb", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("iteration 03 loss per clip (log scale; higher = label less likely)")
    ax.set_ylabel("clips")
    ax.set_title(f"{NAMES[src]}: {len(sc):,} clips, {hours:,.0f} h", loc="left", color=INK, fontsize=11)
    ymax = ax.get_ylim()[1]
    for k, f in enumerate(CUTS):
        thr = loss.quantile(1 - f)
        h = sc.loc[loss > thr, "duration"].sum() / 3600
        ax.axvline(thr, color=ORANGE, lw=1.2, ls="--")
        ax.text(thr * 1.03, ymax * (0.95 - 0.12 * k), f"drop top {f:.0%}\nloss > {thr:.2f}\n({h:.0f} h)",
                color=INK, fontsize=8, va="top")
    ax.grid(axis="y", color=GRID, lw=0.6)

    ax = axes[1, col]
    r = review[review.source == src].copy()
    r["loss"] = r["loss_iter03"]
    for sheet, mk, c in (("random", "o", BLUE), ("flagged", "D", ORANGE)):
        s = r[(r.band == "random") == (sheet == "random")]
        ax.scatter(s["loss"], s["cer_norm"].clip(upper=1.2), s=22, marker=mk, color=c,
                   edgecolor="#fcfcfb", linewidth=0.6, label=f"{sheet} sheet ({len(s)})")
    ax.set_xscale("log")
    ax.set_xlim(axes[0, col].get_xlim())
    ax.set_ylim(-0.03, 1.25)
    ax.set_xlabel("iteration 03 loss per clip")
    ax.set_ylabel("character error, model vs label")
    ax.set_title("reviewed clips: how far the model's transcript is from the label", loc="left", color=INK, fontsize=10)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout()
out = WORK_DIR / "score_distribution.png"
fig.savefig(out, dpi=130)
print(out)
for src in ("du", "cv"):
    sc = load_scores(src)
    print(src, " ".join(f"top{f:.0%}: loss>{sc.loss_iter03.quantile(1-f):.2f} {sc.duration[sc.loss_iter03 > sc.loss_iter03.quantile(1-f)].sum()/3600:.0f}h" for f in CUTS))
