"""Replot the held-out results without retraining or reading a recording."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parents[1] / "results"
methods = [
    ("wait", "GRU, 2 ms lookahead", "#007669", "o"),
    ("now", "GRU, no lookahead", "#B44222", "s"),
    ("crest", "Local crest factor", "#606D87", "^"),
]


def main():
    data = json.loads((RESULTS / "synthetic.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.55), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.975, top=0.73, bottom=0.20, wspace=0.125)
    for ax, kind, title in zip(
        axes, ["tick", "lowpass"], ["Sharp ticks", "Low-pass pulses"], strict=True
    ):
        ax.set_title(title, fontsize=14, fontweight="semibold", color="#182A38", loc="left", pad=13)
        ax.set(ylim=(-0.025, 0.675), xlim=(-7, 13), xticks=[-6, 0, 6, 12])
        ax.set_xticklabels(["−6", "0", "+6", "+12"])
        ax.tick_params(length=0, colors="#475868", labelsize=11, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DEE5EA", lw=0.9)
        for key, label, colour, marker in methods:
            levels = data[kind][key]["by_level"]
            xs = sorted(map(int, levels))
            ys = [levels[str(i)]["matched"] / levels[str(i)]["n"] for i in xs]
            ax.plot(
                xs,
                ys,
                marker=marker,
                label=label,
                color=colour,
                ms=8,
                lw=2.3,
                markeredgewidth=1.1,
                markeredgecolor="white",
                zorder=3,
            )
    axes[0].set_ylabel("Recall", color="#384C5F", fontsize=12, labelpad=8)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        fontsize=11,
        frameon=False,
        labelcolor="#223746",
        bbox_to_anchor=(0.5, 0.997),
    )
    fig.text(
        0.515,
        0.048,
        "Click peak relative to local RMS (dB)",
        color="#384C5F",
        fontsize=12,
        ha="center",
    )
    fig.savefig(RESULTS / "recall.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
