"""Plot measured Module 3 results from the reproducible comparison JSON."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "module3_metrics_2026-12-18.json").read_text(encoding="utf-8"))
keys = ["hybrid_ga_opt", "milp_configured_60pct", "milp_relaxed_0pct"]
labels = ["Hybrid GA + OPT", "MILP · 60% floor", "MILP · 0% floor"]
colors = ["#1565c0", "#8a8f98", "#00897b"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
fig.suptitle("Module 3 performance on the same 30-cargo dispatch window", fontsize=15, weight="bold")

for ax, metric, title, xmax, fmt in [
    (axes[0], "assigned", "Cargos assigned (of 30)", 33, "{:d}"),
    (axes[1], "solve_seconds", "Solve time (seconds)", 0.53, "{:.3f}"),
]:
    values = [data[k][metric] for k in keys]
    bars = ax.barh(labels, values, color=colors, height=0.56)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e2e6ea", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        x = max(bar.get_width(), 0.002)
        ax.text(x + xmax * 0.016, bar.get_y() + bar.get_height() / 2,
                fmt.format(value), va="center", fontsize=10, weight="bold")

fig.text(0.5, -0.015,
         "Configured MILP is optimal at zero assignments because 232.81 t total demand cannot fill any rake to 60%.\n"
         "The 0% floor MILP is a diagnostic scenario; it changes the baseline constraint.",
         ha="center", va="top", fontsize=9, color="#4a5560")

path = HERE / "module3_comparison_2026-12-18.png"
fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
print(path)
