"""Draw final-report figures from results/tables (built by reports/build_final_tables.py)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
OUT = Path(__file__).parent / "figures"
# Validated categorical order (light surface); markers give a second, non-colour cue.
STYLE = {
    "Persistence": ("#2a78d6", "o"), "Seasonal Naive": ("#eb6834", "s"),
    "HistGradientBoosting": ("#1baf7a", "^"), "LSTM-MSE": ("#eda100", "D"),
    "TimesFM 2.5": ("#e87ba4", "v"), "Chronos-2": ("#008300", "P"),
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def panel(ax, table, title, ylabel):
    frame = pd.read_csv(TABLES / table, index_col=0)
    horizons = [int(c) for c in frame.columns]
    for model, (colour, marker) in STYLE.items():
        ax.plot(horizons, frame.loc[model].to_numpy(), color=colour, marker=marker, lw=2,
                ms=6, markeredgecolor=SURFACE, markeredgewidth=1, label=model)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Forecast horizon (hours)", fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xticks(horizons)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_facecolor(SURFACE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=SURFACE)
    panel(axes[0], "final_test_overall_mae.csv", "(a) Overall MAE (lower is better)", "MAE (µg/m³)")
    panel(axes[1], "final_test_q90_episode_csi.csv", "(b) Q90 episode CSI (higher is better)", "CSI")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig2_test_results.png", dpi=200)
    print("saved", OUT / "fig2_test_results.png")


if __name__ == "__main__":
    main()
