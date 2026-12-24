#!/usr/bin/env python3
"""Generate presentation-grade performance charts for FreightOS Module 2 Study 5 (Option B)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "module2_option_b_out"
CHART_DIR = HERE / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Global presentation styling (clean light theme, crisp typography)
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "legend.fontsize": 9,
})

# Colorblind-safe palette
PALETTE = {
    "LightGBM (rolling refit)": "#64748B",
    "LSTM pooled+cal (no emb)": "#3B82F6",
    "LSTM pooled+emb+cal": "#6366F1",
    "LSTM pooled (all corridors)": "#94A3B8",
    "Ensemble: LightGBM + LSTM pooled+cal": "#0EA5E9",
    "Ensemble: LightGBM + LSTM pooled+emb+cal": "#8B5CF6",
    "Ensemble: LightGBM + LSTM pooled": "#14B8A6",
    "Ensemble: LightGBM + LSTM pooled+cal +quantile shift": "#059669",
    "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift": "#D97706",
    "LightGBM (rolling refit) +quantile shift": "#475569",
    "Seasonal Naive (lag=7)": "#DC2626",
    "Naive Persistence": "#991B1B",
    "LSTM zero-shot (leave-one-commodity-out)": "#F59E0B",
    "LSTM+emb+cal zero-shot (leave-one-commodity-out)": "#EA580C",
}

SHORT = {
    "LightGBM (rolling refit)": "LightGBM",
    "LightGBM (rolling refit) +quantile shift": "LightGBM + q-shift",
    "LightGBM (rolling refit) +expectile shift": "LightGBM + exp-shift",
    "LSTM pooled (all corridors)": "LSTM pooled",
    "LSTM pooled+cal (no emb)": "LSTM pooled+cal",
    "LSTM pooled+emb (no cal)": "LSTM pooled+emb",
    "LSTM pooled+emb+cal": "LSTM pooled+emb+cal",
    "Ensemble: LightGBM + LSTM pooled": "Ens: LGB + pooled",
    "Ensemble: LightGBM + LSTM pooled+cal": "Ens: LGB + cal",
    "Ensemble: LightGBM + LSTM pooled+emb+cal": "Ens: LGB + emb+cal",
    "Ensemble: LightGBM + LSTM pooled +quantile shift": "Ens: LGB + pooled + q",
    "Ensemble: LightGBM + LSTM pooled+cal +quantile shift": "Ens: LGB + cal + q",
    "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift": "Ens: LGB + emb+cal + q",
    "LSTM zero-shot (leave-one-commodity-out)": "LOCC (plain)",
    "LSTM+emb+cal zero-shot (leave-one-commodity-out)": "LOCC (emb+cal)",
    "LSTM+emb+cal zero-shot (leave-one-corridor-out)": "LOCO (emb+cal)",
    "Seasonal Naive (lag=7)": "Seasonal Naive (7d)",
    "Naive Persistence": "Naive Persistence",
}

SCENARIO_TITLES = {
    "baseline": "Baseline (Stationary Shared)",
    "hard": "Hard (Regime Shifts & Episodes)",
    "independent": "Independent (Heterogeneous Corridors)",
}

FOOTER = "FreightOS Module 2 — Study 5 (Option B) | 5 seeds × 4 offline Chennai fallback corridors (n=20 blocks/scenario) | 14-day horizon | lower is better unless noted"


def _add_footer(fig: plt.Figure, text: str = FOOTER) -> None:
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8.5, color="#64748B", style="italic")


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def chart_01_overview(summary: pd.DataFrame) -> None:
    models = [
        "Ensemble: LightGBM + LSTM pooled+cal +quantile shift",
        "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift",
        "Ensemble: LightGBM + LSTM pooled+cal",
        "Ensemble: LightGBM + LSTM pooled+emb+cal",
        "LightGBM (rolling refit)",
        "LSTM pooled+cal (no emb)",
        "LSTM pooled+emb+cal",
        "Seasonal Naive (lag=7)",
    ]
    scenarios = ["baseline", "hard", "independent"]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), sharey=True)
    y = np.arange(len(models))
    labels = [SHORT[m] for m in models]

    for row, (col, xlabel) in enumerate([
        ("nmae_mean", "Normalised MAE (nMAE)"),
        ("asym_cost_mean", "Asymmetric Cost (c_under = 2, c_over = 1)"),
    ]):
        for j, sc in enumerate(scenarios):
            ax = axes[row, j]
            sub = summary[summary.scenario == sc].set_index("model")
            vals = [sub.loc[m, col] for m in models]
            colors = [PALETTE[m] for m in models]
            bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor="#FFFFFF", linewidth=0.6)
            best_idx = int(np.argmin(vals))
            bars[best_idx].set_edgecolor("#0F172A")
            bars[best_idx].set_linewidth(1.8)
            vmax = max(vals)
            ax.set_xlim(0, vmax * 1.24)
            for idx, (bar, val) in enumerate(zip(bars, vals)):
                weight = "bold" if idx == best_idx else "normal"
                suffix = " ★" if idx == best_idx else ""
                ax.text(val + vmax * 0.018, bar.get_y() + bar.get_height() / 2,
                        f"{val:.4f}{suffix}", va="center", ha="left",
                        fontsize=8.6, fontweight=weight, color="#0F172A" if idx == best_idx else "#334155")
            if row == 0:
                ax.set_title(SCENARIO_TITLES[sc], pad=10)
            ax.set_xlabel(xlabel)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=9.5, fontweight="medium")
            ax.tick_params(axis="y", labelleft=(j == 0))
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            _clean_spines(ax)

    fig.suptitle("Module 2 Model Performance Across All Three Evaluation Scenarios",
                 fontsize=16, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935,
             "Quantile-shifted ensembles achieve the lowest nMAE and lowest Asymmetric Cost (★) under both Hard and Independent dynamics.",
             ha="center", fontsize=11, color="#475569")
    _add_footer(fig)
    fig.tight_layout(rect=[0.0, 0.032, 1.0, 0.915])
    fig.savefig(CHART_DIR / "01_accuracy_vs_cost_overview.png", dpi=220)
    plt.close(fig)


def chart_02_shift_tradeoff(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.7))
    scenarios = ["baseline", "hard", "independent"]
    show = [
        ("LightGBM (rolling refit)", "o", 95),
        ("LightGBM (rolling refit) +quantile shift", "s", 95),
        ("LSTM pooled+cal (no emb)", "^", 95),
        ("LSTM pooled+emb+cal", "v", 95),
        ("Ensemble: LightGBM + LSTM pooled+cal", "o", 120),
        ("Ensemble: LightGBM + LSTM pooled+cal +quantile shift", "s", 140),
        ("Ensemble: LightGBM + LSTM pooled+emb+cal", "o", 120),
        ("Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift", "s", 140),
    ]
    label_offsets = {
        "baseline": {
            "LightGBM (rolling refit)": (-55, 8),
            "LightGBM (rolling refit) +quantile shift": (8, 5),
            "LSTM pooled+cal (no emb)": (6, -15),
            "LSTM pooled+emb+cal": (-10, 10),
            "Ensemble: LightGBM + LSTM pooled+cal": (-8, -17),
            "Ensemble: LightGBM + LSTM pooled+cal +quantile shift": (9, 7),
            "Ensemble: LightGBM + LSTM pooled+emb+cal": (6, -4),
            "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift": (9, -10),
        },
        "hard": {
            "LightGBM (rolling refit)": (8, -6),
            "LightGBM (rolling refit) +quantile shift": (8, 6),
            "LSTM pooled+cal (no emb)": (-38, -16),
            "LSTM pooled+emb+cal": (-48, -16),
            "Ensemble: LightGBM + LSTM pooled+cal": (-68, -14),
            "Ensemble: LightGBM + LSTM pooled+cal +quantile shift": (9, 9),
            "Ensemble: LightGBM + LSTM pooled+emb+cal": (-10, 10),
            "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift": (9, -10),
        },
        "independent": {
            "LightGBM (rolling refit)": (-52, 9),
            "LightGBM (rolling refit) +quantile shift": (8, -10),
            "LSTM pooled+cal (no emb)": (-68, -12),
            "LSTM pooled+emb+cal": (8, -2),
            "Ensemble: LightGBM + LSTM pooled+cal": (7, -14),
            "Ensemble: LightGBM + LSTM pooled+cal +quantile shift": (9, -10),
            "Ensemble: LightGBM + LSTM pooled+emb+cal": (-48, 12),
            "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift": (9, 6),
        },
    }

    for j, sc in enumerate(scenarios):
        ax = axes[j]
        sub = summary[summary.scenario == sc].set_index("model")
        # Draw arrows from unshifted -> quantile-shifted pairs
        for base_m, shift_m in [
            ("LightGBM (rolling refit)", "LightGBM (rolling refit) +quantile shift"),
            ("Ensemble: LightGBM + LSTM pooled+cal", "Ensemble: LightGBM + LSTM pooled+cal +quantile shift"),
            ("Ensemble: LightGBM + LSTM pooled+emb+cal", "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift"),
        ]:
            x0, y0 = sub.loc[base_m, "under_rate_mean"] * 100, sub.loc[base_m, "asym_cost_mean"]
            x1, y1 = sub.loc[shift_m, "under_rate_mean"] * 100, sub.loc[shift_m, "asym_cost_mean"]
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.3, ls="--", shrinkA=7, shrinkB=7, alpha=0.8))

        # Target under-prediction line for c_under=2, c_over=1 => 1 - TAU = 33.3%
        ax.axvline(33.33, color="#059669", lw=1.4, ls=":", alpha=0.85, zorder=1)
        ax.text(33.7, 0.96, "Target 33.3%\n(optimal τ=2/3)", transform=ax.get_xaxis_transform(),
                fontsize=7.6, color="#047857", va="top",
                bbox=dict(facecolor="#FFFFFF", alpha=0.82, edgecolor="none", pad=1.2))

        for m, marker, size in show:
            xv = sub.loc[m, "under_rate_mean"] * 100
            yv = sub.loc[m, "asym_cost_mean"]
            ax.scatter(xv, yv, s=size, marker=marker, color=PALETTE[m], edgecolor="#FFFFFF", linewidth=1.1, zorder=4)
            dx, dy = label_offsets[sc][m]
            ax.annotate(SHORT[m], (xv, yv), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.4, color="#1E293B", fontweight="medium" if "shift" in m else "normal",
                        bbox=dict(facecolor="#FFFFFF", alpha=0.72, edgecolor="none", pad=0.8), zorder=5)

        ax.set_title(SCENARIO_TITLES[sc], pad=10)
        ax.set_xlabel("Under-prediction Rate (%)")
        if j == 0:
            ax.set_ylabel("Asymmetric Cost (mean, lower is better)")
        ax.set_xlim(29.5, 59.5)
        ymin = sub.loc[[m for m, *_ in show], "asym_cost_mean"].min()
        ymax = sub.loc[[m for m, *_ in show], "asym_cost_mean"].max()
        pad = (ymax - ymin) * 0.25
        ax.set_ylim(max(0, ymin - pad * 0.7), ymax + pad)
        _clean_spines(ax)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Unshifted model", markerfacecolor="#64748B", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", label="Quantile-shifted (+q)", markerfacecolor="#059669", markersize=8.5),
        plt.Line2D([0], [0], marker="^", color="w", label="Single pooled LSTM", markerfacecolor="#3B82F6", markersize=8),
        plt.Line2D([0], [0], color="#64748B", lw=1.3, ls="--", label="Effect of rolling q=2/3 shift"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=4, frameon=True)
    fig.suptitle("Effect of Rolling 2/3-Quantile Shift on Asymmetric Risk & Under-Prediction",
                 fontsize=15.5, fontweight="bold", y=0.975)
    _add_footer(fig)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.87])
    fig.savefig(CHART_DIR / "02_quantile_shift_tradeoff.png", dpi=220)
    plt.close(fig)


def chart_03_cold_start(summary: pd.DataFrame, df_long: pd.DataFrame) -> None:
    models = [
        "LSTM+emb+cal zero-shot (leave-one-commodity-out)",
        "LSTM zero-shot (leave-one-commodity-out)",
        "Seasonal Naive (lag=7)",
        "LightGBM (rolling refit)",
    ]
    scenarios = ["baseline", "hard", "independent"]
    x = np.arange(len(scenarios))
    w = 0.19

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: nMAE grouped bars
    for i, m in enumerate(models):
        means = [summary[(summary.scenario == sc) & (summary.model == m)]["nmae_mean"].iloc[0] for sc in scenarios]
        offset = (i - (len(models) - 1) / 2) * w
        bars = ax1.bar(x + offset, means, width=w * 0.92, color=PALETTE[m], label=SHORT[m],
                       edgecolor="#FFFFFF", linewidth=0.6)
        for bar, val in zip(bars, means):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=7.9, color="#1E293B", rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([SCENARIO_TITLES[s].replace(" (", "\n(") for s in scenarios], fontsize=9.8)
    ax1.set_ylabel("Mean Normalised MAE (nMAE)")
    ax1.set_title("Zero-Shot Cold-Start Error vs. Baselines", pad=10)
    ax1.set_ylim(0, 0.345)
    ax1.legend(loc="upper left", fontsize=8.8)
    ax1.grid(axis="x", visible=False)
    _clean_spines(ax1)

    # Right panel: Win rate (%) of LOCC vs Seasonal Naive (with p-values)
    win_emb, win_plain, p_emb, p_plain = [], [], [], []
    for sc in scenarios:
        piv = df_long[df_long.scenario == sc].pivot_table(index=["seed", "corridor"], columns="model", values="nmae")
        for col, wl, pl in [
            ("LSTM+emb+cal zero-shot (leave-one-commodity-out)", win_emb, p_emb),
            ("LSTM zero-shot (leave-one-commodity-out)", win_plain, p_plain),
        ]:
            d = (piv[col] - piv["Seasonal Naive (lag=7)"]).dropna()
            wl.append(100.0 * (d < 0).sum() / len(d))
            pl.append(float(stats.wilcoxon(d).pvalue))

    w2 = 0.32
    b1 = ax2.bar(x - w2 / 2, win_emb, width=w2 * 0.92,
                 color=PALETTE["LSTM+emb+cal zero-shot (leave-one-commodity-out)"], label="LOCC (emb+cal) vs SN")
    b2 = ax2.bar(x + w2 / 2, win_plain, width=w2 * 0.92,
                 color=PALETTE["LSTM zero-shot (leave-one-commodity-out)"], label="LOCC (plain) vs SN")
    ax2.axhline(50, color="#334155", lw=1.2, ls="--", label="50% (coin flip)")
    for bars, ps in [(b1, p_emb), (b2, p_plain)]:
        for bar, p in zip(bars, ps):
            pct = bar.get_height()
            ptxt = "p<0.001" if p < 0.001 else f"p={p:.2f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, pct + 2.2,
                     f"{pct:.0f}%\n({ptxt})", ha="center", va="bottom", fontsize=7.6, color="#1E293B",
                     bbox=dict(facecolor="#FFFFFF", alpha=0.88, edgecolor="none", pad=0.9), zorder=5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Baseline", "Hard", "Independent"], fontsize=10)
    ax2.set_ylabel("Block Win Rate vs. Seasonal Naive (%)")
    ax2.set_title("Cold-Start (LOCC) Win Rate — Why Gate (iii) Failed", pad=10)
    ax2.set_ylim(0, 118)
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.grid(axis="x", visible=False)
    _clean_spines(ax2)

    fig.suptitle("Cold-Start Generalisation Collapses Under Independent Corridor Dynamics",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.915,
             "Transfer beats Seasonal Naive only when corridors share stationary dynamics (baseline). Under heterogeneous dynamics it is a 50/50 coin flip.",
             ha="center", fontsize=10.5, color="#475569")
    _add_footer(fig)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.895])
    fig.savefig(CHART_DIR / "03_cold_start_degradation.png", dpi=220)
    plt.close(fig)


def chart_04_cd_ranks(rank_tests: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), sharex=True)
    scenarios = ["baseline", "hard", "independent"]

    for row, (metric, mtitle) in enumerate([("mae", "MAE Mean Rank"), ("asym_cost", "Asymmetric Cost Mean Rank")]):
        for j, sc in enumerate(scenarios):
            ax = axes[row, j]
            sub = rank_tests[
                (rank_tests.scenario == sc) & (rank_tests.model_set == "ensemble") & (rank_tests.metric == metric)
            ].sort_values("mean_rank")
            cd = float(sub["nemenyi_cd"].iloc[0])
            best = float(sub["mean_rank"].iloc[0])
            fp = float(sub["friedman_p"].iloc[0])
            y = np.arange(len(sub))
            colors = [PALETTE.get(m, "#64748B") for m in sub["model"]]
            alphas = [0.95 if t else 0.42 for t in sub["tied_with_best"]]

            for yi, (_, r), c, a in zip(y, sub.iterrows(), colors, alphas):
                ax.barh(yi, r["mean_rank"], color=c, alpha=a, height=0.64,
                        edgecolor="#0F172A" if r["mean_rank"] == best else "#FFFFFF",
                        linewidth=1.5 if r["mean_rank"] == best else 0.6)
                ax.text(r["mean_rank"] + 0.14, yi, f"{r['mean_rank']:.2f}",
                        va="center", ha="left", fontsize=8.5,
                        fontweight="bold" if r["tied_with_best"] else "normal", color="#0F172A" if r["tied_with_best"] else "#64748B")

            # Draw CD cutoff line from best model
            ax.axvline(best + cd, color="#DC2626", lw=1.4, ls="--", zorder=3)
            ax.text(best + cd, len(sub) - 0.55, f" CD cutoff ({best+cd:.2f})",
                    fontsize=7.6, color="#B91C1C", va="bottom", ha="left" if best + cd < 6.8 else "right")

            ax.set_yticks(y)
            ax.set_yticklabels([SHORT.get(m, m) for m in sub["model"]], fontsize=8.8)
            ax.invert_yaxis()
            ax.set_xlim(0, 10.1)
            ax.set_xlabel(f"{mtitle} (p={fp:.1e})", fontsize=9.5)
            if row == 0:
                ax.set_title(SCENARIO_TITLES[sc], pad=10)
            ax.grid(axis="y", visible=False)
            _clean_spines(ax)

    legend_handles = [
        Patch(facecolor="#0EA5E9", alpha=0.95, edgecolor="#0F172A", label="Statistically tied with best (within Nemenyi CD = 2.69; k=9, n=20)"),
        Patch(facecolor="#64748B", alpha=0.42, label="Significantly worse than best (> CD)"),
        plt.Line2D([0], [0], color="#DC2626", lw=1.4, ls="--", label="Best rank + Nemenyi CD cutoff"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, fontsize=9)
    fig.suptitle("Friedman + Nemenyi Critical Difference Rankings (Ensemble Comparison Set)",
                 fontsize=15.5, fontweight="bold", y=0.975)
    _add_footer(fig)
    fig.tight_layout(rect=[0.0, 0.032, 1.0, 0.885])
    fig.savefig(CHART_DIR / "04_critical_difference_ranks.png", dpi=220)
    plt.close(fig)


def chart_05_distributions(df_long: pd.DataFrame) -> None:
    models = [
        "Ensemble: LightGBM + LSTM pooled+cal +quantile shift",
        "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift",
        "Ensemble: LightGBM + LSTM pooled+cal",
        "LightGBM (rolling refit)",
        "LSTM pooled+cal (no emb)",
        "Seasonal Naive (lag=7)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8), sharey="col")
    rng = np.random.default_rng(42)

    for row, sc in enumerate(["hard", "independent"]):
        sub = df_long[df_long.scenario == sc]
        for col_idx, (metric, mtitle) in enumerate([
            ("nmae", "Normalised MAE (nMAE) Distribution"),
            ("asym_cost", "Asymmetric Cost (c_under = 2) Distribution"),
        ]):
            ax = axes[row, col_idx]
            data = [sub[sub.model == m][metric].to_numpy() for m in models]
            bp = ax.boxplot(
                data, vert=False, patch_artist=True, widths=0.58, showfliers=False,
                medianprops=dict(color="#0F172A", linewidth=2.0),
                whiskerprops=dict(color="#475569", linewidth=1.1),
                capprops=dict(color="#475569", linewidth=1.1),
            )
            for patch, m in zip(bp["boxes"], models):
                patch.set_facecolor(PALETTE[m])
                patch.set_alpha(0.55)
                patch.set_edgecolor(PALETTE[m])
                patch.set_linewidth(1.2)
            # Jittered block points
            for idx, (vals, m) in enumerate(zip(data, models), start=1):
                jitter = rng.uniform(-0.18, 0.18, size=len(vals))
                ax.scatter(vals, idx + jitter, s=18, color=PALETTE[m], edgecolor="#FFFFFF", linewidth=0.3, alpha=0.85, zorder=3)
            ax.set_yticks(range(1, len(models) + 1))
            ax.set_yticklabels([SHORT[m] for m in models], fontsize=9.3)
            ax.tick_params(axis="y", labelleft=(col_idx == 0))
            ax.invert_yaxis()
            ax.set_title(f"{SCENARIO_TITLES[sc].split(' (')[0]} — {mtitle.replace(' Distribution', '')}", pad=8, fontsize=11.5)
            ax.set_xlabel(metric if col_idx == 0 else "asym_cost")
            ax.grid(axis="y", visible=False)
            _clean_spines(ax)

    fig.suptitle("Robustness Across 20 Blocks (5 Seeds × 4 Corridors): Spread & Outlier Behavior",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935,
             "Boxes show IQR and median across individual (seed, corridor) blocks; dots show every block. Shifted ensembles reduce both median and tail risk.",
             ha="center", fontsize=10.3, color="#475569")
    _add_footer(fig)
    fig.tight_layout(rect=[0.0, 0.032, 1.0, 0.915])
    fig.savefig(CHART_DIR / "05_distribution_boxplots.png", dpi=220)
    plt.close(fig)


def chart_06_gate_scorecard(summary: pd.DataFrame, rank_tests: pd.DataFrame, df_long: pd.DataFrame) -> None:
    cols = [
        "(i) MAE ≤ CD\nHard",
        "(i) MAE ≤ CD\nIndependent",
        "(i) MAE ≤ CD\nBaseline*",
        "(ii) Cost < LGB\nBaseline",
        "(ii) Cost < LGB\nHard",
        "(ii) Cost < LGB\nIndependent",
        "(iii) LOCC < SN\nBaseline",
        "(iii) LOCC < SN\nHard",
        "(iii) LOCC < SN\nIndependent",
    ]
    candidates = [
        ("Ens: LGB + cal + q", "Ensemble: LightGBM + LSTM pooled+cal +quantile shift", "LSTM+emb+cal zero-shot (leave-one-commodity-out)"),
        ("Ens: LGB + emb+cal + q", "Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift", "LSTM+emb+cal zero-shot (leave-one-commodity-out)"),
        ("Ens: LGB + cal", "Ensemble: LightGBM + LSTM pooled+cal", "LSTM+emb+cal zero-shot (leave-one-commodity-out)"),
        ("Ens: LGB + emb+cal", "Ensemble: LightGBM + LSTM pooled+emb+cal", "LSTM+emb+cal zero-shot (leave-one-commodity-out)"),
        ("LSTM pooled+cal", "LSTM pooled+cal (no emb)", "LSTM zero-shot (leave-one-commodity-out)"),
        ("LSTM pooled+emb+cal", "LSTM pooled+emb+cal", "LSTM+emb+cal zero-shot (leave-one-commodity-out)"),
    ]

    # Build matrix: 2=PASS (green), 1=INFO/TRADEOFF (amber), 0=FAIL (red)
    val_mat = np.zeros((len(candidates), len(cols)), dtype=int)
    txt_mat = [["" for _ in cols] for _ in candidates]

    for i, (_, m, locc) in enumerate(candidates):
        for j, sc in enumerate(["hard", "independent", "baseline"]):
            rt_row = rank_tests[
                (rank_tests.scenario == sc) & (rank_tests.model_set == "ensemble")
                & (rank_tests.metric == "mae") & (rank_tests.model == m)
            ]
            if len(rt_row):
                tied = bool(rt_row.iloc[0]["tied_with_best"])
                rk = float(rt_row.iloc[0]["mean_rank"])
                if tied:
                    val_mat[i, j] = 2
                    txt_mat[i][j] = f"PASS\n(r={rk:.2f})"
                else:
                    val_mat[i, j] = 1 if sc == "baseline" and "shift" in m else 0
                    txt_mat[i][j] = f"{'INFO' if val_mat[i, j]==1 else 'FAIL'}\n(r={rk:.2f})"
            else:
                val_mat[i, j] = 0
                txt_mat[i][j] = "N/A"

        for j, sc in enumerate(["baseline", "hard", "independent"]):
            piv = df_long[df_long.scenario == sc].pivot_table(index=["seed", "corridor"], columns="model", values="asym_cost")
            d = (piv[m] - piv["LightGBM (rolling refit)"]).dropna()
            p = float(stats.wilcoxon(d).pvalue)
            wins = int((d < 0).sum())
            passed = (p < 0.05) and (d.median() < 0)
            val_mat[i, 3 + j] = 2 if passed else 0
            ptxt = "p<1e-3" if p < 0.001 else f"p={p:.3f}"
            txt_mat[i][3 + j] = f"{'PASS' if passed else 'FAIL'}\n{wins}/20, {ptxt}"

        for j, sc in enumerate(["baseline", "hard", "independent"]):
            piv = df_long[df_long.scenario == sc].pivot_table(index=["seed", "corridor"], columns="model", values="nmae")
            d = (piv[locc] - piv["Seasonal Naive (lag=7)"]).dropna()
            p = float(stats.wilcoxon(d).pvalue)
            wins = int((d < 0).sum())
            passed = (p < 0.05) and (d.median() < 0)
            val_mat[i, 6 + j] = 2 if passed else 0
            ptxt = "p<1e-3" if p < 0.001 else f"p={p:.2f}"
            txt_mat[i][6 + j] = f"{'PASS' if passed else 'FAIL'}\n{wins}/20, {ptxt}"

    color_map = {2: "#DCFCE7", 1: "#FEF3C7", 0: "#FEE2E2"}
    text_color = {2: "#166534", 1: "#92400E", 0: "#991B1B"}

    fig, ax = plt.subplots(figsize=(15.5, 6.2))
    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, len(candidates))
    for i in range(len(candidates)):
        for j in range(len(cols)):
            v = val_mat[i, j]
            rect = plt.Rectangle((j + 0.04, len(candidates) - 1 - i + 0.07), 0.92, 0.86,
                                 facecolor=color_map[v], edgecolor="#FFFFFF", linewidth=1.6, zorder=2)
            ax.add_patch(rect)
            ax.text(j + 0.5, len(candidates) - 1 - i + 0.5, txt_mat[i][j],
                    ha="center", va="center", fontsize=8.4, fontweight="bold", color=text_color[v], zorder=3)

    # Group separator lines
    ax.axvline(3, color="#334155", lw=2.0, zorder=4)
    ax.axvline(6, color="#334155", lw=2.0, zorder=4)

    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(cols, fontsize=8.9, fontweight="medium")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(candidates)) + 0.5)
    ax.set_yticklabels([c[0] for c in reversed(candidates)], fontsize=10, fontweight="bold")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)

    # Bottom group titles
    ax.text(1.5, -0.32, "Criterion (i): Accuracy (Nemenyi CD = 2.69)", ha="center", fontsize=9.8, fontweight="bold", color="#334155")
    ax.text(4.5, -0.32, "Criterion (ii): Asymmetric Cost vs LightGBM", ha="center", fontsize=9.8, fontweight="bold", color="#334155")
    ax.text(7.5, -0.32, "Criterion (iii): Cold-Start LOCC (pooled separate)", ha="center", fontsize=9.8, fontweight="bold", color="#334155")

    fig.suptitle("Pre-Registered Option B Decision-Gate Scorecard — Verdict: NOT PASSED",
                 fontsize=15.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.915,
             "Shifted ensembles pass ALL accuracy & business-cost criteria in Hard & Independent; DEFAULT_MODEL stays 'lstm' because cold-start LOCC fails (iii).",
             ha="center", fontsize=10.3, color="#475569")
    _add_footer(fig, "*Baseline (i) is informational under Option B (non-Prophet); upward quantile shift intentionally trades slight MAE for lower asymmetric cost.  |  " + FOOTER.split(" | ", 1)[1])
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.89])
    fig.savefig(CHART_DIR / "06_option_b_gate_scorecard.png", dpi=220)
    plt.close(fig)


def main() -> None:
    summary = pd.read_csv(DATA_DIR / "summary_by_scenario.csv")
    df_long = pd.read_csv(DATA_DIR / "results_long.csv")
    rank_tests = pd.read_csv(DATA_DIR / "rank_tests.csv")

    chart_01_overview(summary)
    chart_02_shift_tradeoff(summary)
    chart_03_cold_start(summary, df_long)
    chart_04_cd_ranks(rank_tests)
    chart_05_distributions(df_long)
    chart_06_gate_scorecard(summary, rank_tests, df_long)
    print(f"Generated 6 presentation charts in {CHART_DIR}")


if __name__ == "__main__":
    main()
