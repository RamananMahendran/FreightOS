"""Cold-Start Benchmark on Live Chennai AGE Corridors:
Compares Old LOCC (static norm + abs target + squared CostMatrixLoss) against:
  1. Seasonal Naive (lag=7)
  2. RevIN + Seasonal-Naive Residual + Pinball (tau=2/3) pooled LSTM (LOCC)
  3. RevIN + SN-Residual + Pinball + Day-0 Topology/Macro Priors (LOCC)
  4. RevIN + SN-Residual + Pinball + Online Residual Hedge vs Seasonal Naive (LOCC)
  5. LightGBM (in-sample upper bound reference, sees target corridor history)
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Module2"))

from Module2 import demand_pipeline_version3 as m2
from Module2 import module2_eval_harness as H_MOD

OUT_DIR = ROOT / "Module2" / "cold_start_revin_out"
HORIZON = H_MOD.HORIZON
LOOKBACK = H_MOD.LOOKBACK
TAU = H_MOD.TAU  # 2/3
LAG = 7

# Seasonal-naive offset vector: always <= 0 so strictly uses past data
_K = np.arange(1, HORIZON + 1)
SNAIVE_OFF = _K - LAG * np.ceil(_K / LAG).astype(int)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = TAU) -> torch.Tensor:
    err = target - pred
    return torch.maximum(tau * err, (tau - 1.0) * err).mean()


class RevINResidualLSTM(nn.Module):
    """Per-window RevIN-normalised LSTM predicting scaled delta over Seasonal Naive (lag=7).
    Outputs delta in window-std units; caller multiplies by win_sd and adds snaive(t+1..t+H)."""

    def __init__(self, n_past_feats: int, n_cal: int, n_prior: int = 0, hidden: int = 64, horizon: int = HORIZON):
        super().__init__()
        self.use_prior = n_prior > 0
        self.lstm = nn.LSTM(n_past_feats, hidden, batch_first=True)
        self.dec = nn.Sequential(
            nn.Linear(hidden + n_cal + n_prior + 1, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.horizon = horizon
        self.register_buffer("hpos", torch.linspace(0.0, 1.0, horizon))

    def forward(self, x, cal, prior=None):
        B, _, _ = x.shape
        H = self.horizon
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1][:, None, :].expand(B, H, -1)
        hp = self.hpos[None, :, None].expand(B, H, 1)
        parts = [h, cal, hp]
        if self.use_prior:
            parts.append(prior[:, None, :].expand(B, H, -1))
        return self.dec(torch.cat(parts, dim=-1)).squeeze(-1)


def _revin_windows(y: np.ndarray, dates: pd.DatetimeIndex, cal: np.ndarray, origins: list[int], prior_vec: np.ndarray):
    """Builds leak-free RevIN input windows, future calendar, Seasonal-Naive baselines, win_sd, and targets."""
    dow = (dates.dayofweek.to_numpy(dtype=np.float32) / 6.0)
    m = dates.month.to_numpy(dtype=np.float32)
    msin = np.sin(2 * np.pi * m / 12.0)
    mc = np.cos(2 * np.pi * m / 12.0)

    xs, cs, sn_arr, sds, ys = [], [], [], [], []
    for t in origins:
        win = y[t - LOOKBACK + 1 : t + 1].astype(np.float32)
        mu = float(np.median(win))
        # Robust scale: fallback to std/1.0 if window is flat
        iqr = float(np.percentile(win, 75) - np.percentile(win, 25)) / 1.349
        sd = max(iqr, float(win.std()), 1e-3 * max(abs(mu), 1.0), 1e-6)
        wn = (win - mu) / sd
        l7 = np.concatenate([np.full(7, wn[0], dtype=np.float32), wn[:-7]])
        l14 = np.concatenate([np.full(14, wn[0], dtype=np.float32), wn[:-14]])
        idx = slice(t - LOOKBACK + 1, t + 1)
        feats = np.stack([wn, dow[idx], msin[idx], mc[idx], l7, l14], axis=1)
        sn = y[t + SNAIVE_OFF].astype(np.float32)
        xs.append(feats)
        cs.append(cal[t + 1 : t + 1 + HORIZON])
        sn_arr.append(sn)
        sds.append(sd)
        if t + HORIZON < len(y):
            ys.append(y[t + 1 : t + 1 + HORIZON].astype(np.float32))
        else:
            ys.append(np.zeros(HORIZON, dtype=np.float32))
    X = torch.from_numpy(np.stack(xs).astype(np.float32))
    C = torch.from_numpy(np.stack(cs).astype(np.float32))
    P = torch.from_numpy(np.repeat(prior_vec[None, :].astype(np.float32), len(origins), axis=0))
    SN = torch.from_numpy(np.stack(sn_arr).astype(np.float32))
    SD = torch.from_numpy(np.asarray(sds, dtype=np.float32)[:, None])
    Y = torch.from_numpy(np.stack(ys).astype(np.float32))
    return X, C, P, SN, SD, Y


def _train_revin(prep, train_keys, target_keys, S, o_te, seed, use_prior=False, epochs=15, patience=4, batch_size=128):
    tr_o = H_MOD.origins_train(S, LOOKBACK, HORIZON)
    va_o = H_MOD.origins_val(S, HORIZON)

    def gather(keys, origins):
        parts = [_revin_windows(prep[k]["y"], prep[k]["dates"], prep[k]["cal"], origins, prep[k]["prior"]) for k in keys]
        return tuple(torch.cat([q[i] for q in parts]) for i in range(6))

    Xtr, Ctr, Ptr, SNtr, SDtr, Ytr = gather(train_keys, tr_o)
    Xva, Cva, Pva, SNva, SDva, Yva = gather(train_keys, va_o)
    # Target in window-std units relative to Seasonal Naive (capped for stability against huge outliers)
    Rtr = torch.clamp((Ytr - SNtr) / SDtr, -8.0, 8.0)
    Rva = torch.clamp((Yva - SNva) / SDva, -8.0, 8.0)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_prior = Ptr.shape[1] if use_prior else 0
    model = RevINResidualLSTM(Xtr.shape[2], Ctr.shape[2], n_prior=n_prior)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

    best, best_state, stale = math.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Rtr), generator=gen)
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(Xtr[idx], Ctr[idx], Ptr[idx] if use_prior else None)
            loss = pinball_loss(pred, Rtr[idx], TAU)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva, Cva, Pva if use_prior else None)
            v = pinball_loss(pv, Rva, TAU).item()
        if v < best - 1e-6:
            best, stale, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    out = {}
    for k in target_keys:
        Xte, Cte, Pte, SNte, SDte, _ = _revin_windows(
            prep[k]["y"], prep[k]["dates"], prep[k]["cal"], o_te, prep[k]["prior"]
        )
        with torch.no_grad():
            delta = model(Xte, Cte, Pte if use_prior else None)
            pred = torch.clamp(SNte + delta * SDte, min=0.0).numpy()
        out[k] = pred
    return out


def _online_hedge(pred_model: np.ndarray, pred_sn: np.ndarray, act: np.ndarray, o_te: list[int], eta: float = 4.0) -> np.ndarray:
    """Strictly causal convex blend of RevIN-model and Seasonal Naive using realized pinball losses."""
    out = np.empty_like(pred_model)
    scale = max(float(np.median(np.abs(pred_sn[0]))), 1e-6)
    o_arr = np.asarray(o_te, dtype=int)
    for i in range(len(o_te)):
        n_ok = int(np.searchsorted(o_arr[:i], o_te[i] - HORIZON, side="right"))
        if n_ok < 2:
            w = 0.5
        else:
            a = act[:n_ok]
            e_m = a - pred_model[:n_ok]
            e_s = a - pred_sn[:n_ok]
            l_m = float(np.maximum(TAU * e_m, (TAU - 1.0) * e_m).mean() / scale)
            l_s = float(np.maximum(TAU * e_s, (TAU - 1.0) * e_s).mean() / scale)
            # Softmin (exponential weights) with temperature eta
            m_min = min(l_m, l_s)
            wm = math.exp(-eta * (l_m - m_min))
            ws = math.exp(-eta * (l_s - m_min))
            w = wm / (wm + ws)
        out[i] = w * pred_model[i] + (1.0 - w) * pred_sn[i]
    return out


def _train_old_locc(prep_old, train_keys, target_keys, S, o_te, seed, epochs=15, patience=4, batch_size=128):
    """Exact Study 5 plain LOCC baseline (static train mean/std, absolute y_norm, squared CostMatrixLoss)."""
    tr_o = H_MOD.origins_train(S, LOOKBACK, HORIZON)
    va_o = H_MOD.origins_val(S, HORIZON)

    def cat(keys, origins):
        parts = [H_MOD.make_windows(prep_old[k]["feats"], prep_old[k]["yn"], origins, LOOKBACK, HORIZON) for k in keys]
        return torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts])

    Xtr, Ytr = cat(train_keys, tr_o)
    Xva, Yva = cat(train_keys, va_o)
    torch.manual_seed(seed)
    model = H_MOD.RecurrentForecaster(Xtr.shape[2], H_MOD.NNConfig("LSTM pooled", "LSTM"), HORIZON)
    H_MOD.train_best_checkpoint(
        model, lambda m, x, y: H_MOD.cost_matrix_loss(m(x), y, 2.0), lambda m, x: m(x),
        Xtr, Ytr, Xva, Yva, 1.0, seed, epochs=epochs, lr=1e-3, patience=patience, batch_size=batch_size,
    )
    out = {}
    for k in target_keys:
        Xte, _ = H_MOD.make_windows(prep_old[k]["feats"], prep_old[k]["yn"], o_te, LOOKBACK, HORIZON)
        with torch.no_grad():
            out[k] = model(Xte).numpy() * prep_old[k]["sd"] + prep_old[k]["mu0"]
    return out


def make_chart(df: pd.DataFrame, out_dir: Path, n_corridors: int, n_seeds: int) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FAFBFC", "axes.edgecolor": "#CBD5E1",
        "axes.grid": True, "grid.color": "#E2E8F0", "grid.linestyle": "--", "axes.axisbelow": True,
        "font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.titleweight": "bold",
    })
    order = [
        "Seasonal Naive (lag=7)",
        "Old LOCC (static norm, CostMatrix)",
        "RevIN + SN-Res + Pinball (LOCC)",
        "RevIN + SN-Res + Pinball + Priors (LOCC)",
        "RevIN + SN-Res + Pinball + Hedge (LOCC)",
        "LightGBM (in-sample ref)",
    ]
    short = {
        "Seasonal Naive (lag=7)": "Seasonal Naive (7d)",
        "Old LOCC (static norm, CostMatrix)": "Old LOCC (static/sq)",
        "RevIN + SN-Res + Pinball (LOCC)": "RevIN+SN-Res+Pinball",
        "RevIN + SN-Res + Pinball + Priors (LOCC)": "RevIN+SN-Res+Priors",
        "RevIN + SN-Res + Pinball + Hedge (LOCC)": "RevIN+SN-Res+Hedge",
        "LightGBM (in-sample ref)": "LightGBM (in-sample)",
    }
    colors = ["#DC2626", "#94A3B8", "#0EA5E9", "#8B5CF6", "#059669", "#475569"]
    scenarios = ["baseline", "hard", "independent"]
    titles = {"baseline": "Baseline (Stationary)", "hard": "Hard (Regime Shifts)", "independent": "Independent (Heterogeneous)"}

    fig, axes = plt.subplots(3, 3, figsize=(16.2, 11.0), sharey=True)
    y = np.arange(len(order))
    for r, (metric, mlabel) in enumerate([
        ("nmae", "nMAE (lower is better)"),
        ("asym_cost", "Asymmetric Cost (c_u=2)"),
        ("npinball_q67", "nPinball q=0.67 (lower is better)"),
    ]):
        for j, sc in enumerate(scenarios):
            ax = axes[r, j]
            sub = df[df.scenario == sc].groupby("model")[metric].mean()
            vals = [float(sub[m]) for m in order]
            bars = ax.barh(y, vals, color=colors, height=0.66, edgecolor="#FFFFFF", linewidth=0.7)
            # Highlight best LOCC model (indices 1..4)
            locc_vals = vals[1:5]
            best_locc = 1 + int(np.argmin(locc_vals))
            bars[best_locc].set_edgecolor("#0F172A")
            bars[best_locc].set_linewidth(1.8)
            vmax = max(vals)
            ax.set_xlim(0, vmax * 1.25)
            for idx, (bar, v) in enumerate(zip(bars, vals)):
                suffix = " ★" if idx == best_locc else ""
                ax.text(v + vmax * 0.018, bar.get_y() + bar.get_height() / 2, f"{v:.4f}{suffix}",
                        va="center", fontsize=8.4, fontweight="bold" if idx == best_locc else "normal")
            if r == 0:
                ax.set_title(titles[sc], pad=8)
            ax.set_xlabel(mlabel)
            ax.set_yticks(y)
            ax.set_yticklabels([short[m] for m in order], fontsize=9.2)
            ax.tick_params(axis="y", labelleft=(j == 0))
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle("Cold-Start Upgrade Benchmark on Live Chennai AGE Rail Corridors",
                 fontsize=15.5, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935,
             f"{n_corridors} real gravity-ranked freight_network corridors × {n_seeds} seeds (n={n_corridors*n_seeds} blocks/scenario) | ★ = best zero-shot LOCC model",
             ha="center", fontsize=10.5, color="#475569")
    fig.text(0.5, 0.012,
             "Synthetic demand calibrated to IR macro priors over real Chennai AGE corridor topology | Whole-commodity holdout (LOCC) | 14-day horizon",
             ha="center", fontsize=8.5, color="#64748B", style="italic")
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.915])
    fig.savefig(out_dir / "cold_start_revin_comparison.png", dpi=220)
    plt.close(fig)


def main() -> None:
    corridors_file = OUT_DIR / "age_corridors.json"
    if not corridors_file.exists():
        sys.exit(f"Missing {corridors_file}. Run Module2/export_age_corridors.py first.")
    meta = json.loads(corridors_file.read_text(encoding="utf-8"))
    corridors = [(c["origin"], c["dest"], c["commodity"], c["weight"]) for c in meta]
    meta_by_label = {H_MOD.corridor_label(c["origin"], c["dest"], c["commodity"]): c for c in meta}

    growth = m2.fit_commodity_growth_rates(m2.load_annual_dataset(), m2.load_recent_dataset())
    seasonal = m2.fit_monthly_seasonal_index(m2.load_monthly_dataset())

    # Check if any corridor labels collide (same endpoints + same commodity)
    labels = [H_MOD.corridor_label(o, d, c) for o, d, c, _ in corridors]
    assert len(labels) == len(set(labels)), "Duplicate corridor labels found"

    scenarios = ["baseline", "hard", "independent"]
    seeds = [42, 43]
    t0 = time.time()
    rows = []

    for sc in scenarios:
        for seed in seeds:
            series = H_MOD.synthesize_series(corridors, growth, seasonal, sc, seed, n_years=3)
            keys = list(series)
            n = len(series[keys[0]][1])
            S = H_MOD.make_splits(n)
            o_te = H_MOD.origins_test(S, HORIZON, stride=5)

            prep, prep_old = {}, {}
            for k, (dates, y) in series.items():
                mc = meta_by_label[k]
                comm = mc["commodity"]
                mu0, sd = float(y[:S.a].mean()), float(y[:S.a].std() + 1e-6)
                yn = (y - mu0) / sd
                # Day-0 observable numeric descriptors (no discrete ID cliff)
                prior = np.array([
                    math.log1p(mc["distance_km"]) / 5.0,
                    math.log1p(mc["origin_deg"]) / 3.0,
                    math.log1p(mc["dest_deg"]) / 3.0,
                    growth.get(comm, 0.03) * 10.0,
                ], dtype=np.float32)
                prep[k] = dict(y=y, dates=dates, cal=m2.calendar_covariates(dates), commodity=comm, prior=prior)
                prep_old[k] = dict(feats=H_MOD.build_features(yn, dates), yn=yn, mu0=mu0, sd=sd, commodity=comm)

            comms = sorted({prep[k]["commodity"] for k in keys})
            preds_old, preds_rev, preds_pri = {}, {}, {}
            for c in comms:
                held = [k for k in keys if prep[k]["commodity"] == c]
                rest = [k for k in keys if prep[k]["commodity"] != c]
                if not rest:
                    continue
                preds_old.update(_train_old_locc(prep_old, rest, held, S, o_te, seed))
                preds_rev.update(_train_revin(prep, rest, held, S, o_te, seed, use_prior=False))
                preds_pri.update(_train_revin(prep, rest, held, S, o_te, seed, use_prior=True))

            for k in keys:
                dates, y = series[k]
                act = np.stack([y[t + 1 : t + 1 + HORIZON] for t in o_te])
                scale = float(act.mean())
                p_sn = H_MOD.forecast_seasonal_naive(y, o_te, HORIZON)
                p_lgb = H_MOD.forecast_lightgbm_rolling(y, dates, o_te, HORIZON, refit_every=4, seed=seed)
                p_hedge = _online_hedge(preds_rev[k], p_sn, act, o_te)

                model_map = {
                    "Seasonal Naive (lag=7)": p_sn,
                    "Old LOCC (static norm, CostMatrix)": preds_old[k],
                    "RevIN + SN-Res + Pinball (LOCC)": preds_rev[k],
                    "RevIN + SN-Res + Pinball + Priors (LOCC)": preds_pri[k],
                    "RevIN + SN-Res + Pinball + Hedge (LOCC)": p_hedge,
                    "LightGBM (in-sample ref)": p_lgb,
                }
                for mname, p in model_map.items():
                    rows.append(dict(scenario=sc, seed=seed, corridor=k, commodity=prep[k]["commodity"],
                                     model=mname, **H_MOD.point_metrics(p, act, scale)))
            print(f"[{time.time() - t0:6.1f}s] {sc:11s} seed={seed} done ({len(keys)} corridors, {len(comms)} commodities)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "results_long.csv", index=False)
    summary = df.groupby(["scenario", "model"])[["nmae", "asym_cost", "npinball_q67", "under_rate", "bias_pct"]].mean().reset_index()
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    comp_rows = []
    for sc in scenarios:
        print(f"\n{'='*92}\nSCENARIO: {sc}  (n={len(corridors)*len(seeds)} blocks = {len(seeds)} seeds x {len(corridors)} real AGE corridors)\n{'='*92}")
        print(summary[summary.scenario == sc].sort_values("npinball_q67").round(4).to_string(index=False))
        for metric in ("nmae", "asym_cost", "npinball_q67"):
            piv = df[df.scenario == sc].pivot_table(index=["seed", "corridor"], columns="model", values=metric)
            for cand in (
                "Old LOCC (static norm, CostMatrix)",
                "RevIN + SN-Res + Pinball (LOCC)",
                "RevIN + SN-Res + Pinball + Priors (LOCC)",
                "RevIN + SN-Res + Pinball + Hedge (LOCC)",
            ):
                for base in ("Seasonal Naive (lag=7)", "Old LOCC (static norm, CostMatrix)"):
                    if cand == base:
                        continue
                    d = (piv[cand] - piv[base]).dropna()
                    p = float(stats.wilcoxon(d).pvalue) if (d != 0).any() else float("nan")
                    comp_rows.append(dict(scenario=sc, metric=metric, candidate=cand, baseline=base,
                                          wins=int((d < 0).sum()), n=len(d), med_diff=float(d.median()), p=p))
                    if metric in ("nmae", "npinball_q67"):
                        print(f"  [{metric:12s}] {cand} vs {base}: wins={(d<0).sum()}/{len(d)} med={d.median():+.4f} p={p:.4g}")

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "comparisons.csv", index=False)
    make_chart(df, OUT_DIR, len(corridors), len(seeds))
    print(f"\nSaved cold-start RevIN benchmark results & chart to {OUT_DIR}")


if __name__ == "__main__":
    main()
