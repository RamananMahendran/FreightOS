# FreightOS Module 2 — Study 5 (Option B) Run Details, Environment, Dataset & Metrics

**Date:** 24 December 2026  
**Benchmark Directory:** `Module2/module2_option_b_out/`  
**Presentation Folder:** `Module2/study5_presentation_2026-12-24/`  
**Verdict:** **Option B Decision Gate — NOT PASSED** (cold-start criterion (iii) failed under `hard` and `independent`). *Post-review update (24 Dec 2026):* `DEFAULT_MODEL` in `Module2/demand_pipeline_version3.py` was explicitly promoted by the project owner to **`"ensemble"`** (`use_emb=False`, ensemble-level `DEFAULT_SHIFT = "quantile"`, i.e. **`Ensemble: LightGBM + LSTM pooled+cal +quantile shift`**).

---

## 1. Executive Summary

- **Strongest overall models under realistic non-stationary dynamics (`hard` and `independent`):** **`Ensemble: LightGBM + LSTM pooled+cal +quantile shift`** and **`Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift`**.
  - Both achieve the **lowest `nMAE`** and **lowest `asym_cost`** in both `hard` and `independent`.
  - Both are the **only candidates** that statistically beat `LightGBM (rolling refit)` on `asym_cost` (`underestimate_penalty = 2.0`, paired Wilcoxon $p < 0.05$) in **all three scenarios** (`baseline`, `hard`, and `independent`).
- **Why the embedding default was flipped to calendar-only (D-04b):** Unshifted `Ensemble: LightGBM + LSTM pooled+cal` outranks `emb+cal` in both `hard` (rank `2.90` vs `3.60`, `nMAE 0.1521` vs `0.1555`) and `independent` (rank `3.50` vs `4.00`, `nMAE 0.2179` vs `0.2239`).
- **Why the Option B gate did NOT pass:** Criterion (iii) tests zero-shot cold-start transfer (`LOCC`, whole commodity withheld) against `Seasonal Naive (lag=7)`. It passes strongly on shared stationary `baseline` (`19/20`, $p = 5.7\times10^{-6}$), but fails on `hard` (`13/20`, $p = 0.571$) and collapses to a coin flip on `independent` (`10/20`, $p = 0.701$).

---

## 2. Run Details & Configuration

| Field | Value |
|---|---|
| Harness Script | `Module2/module2_eval_harness.py` (v6) |
| Model / Pipeline Module | `Module2/demand_pipeline_version3.py` |
| Exact Command | `python -u -W ignore::UserWarning Module2/module2_eval_harness.py --scenarios baseline hard independent --n-seeds 5 --no-per-corridor-nn --pooled pooled --emb all --emb-ablate --skip-prophet --plots --out-dir Module2/module2_option_b_out` |
| Wall-Clock Duration | **3,843 s** (`1h 04m 03s`, exit code `0`) |
| Completion Timestamp | `2026-12-24 17:49:51 +05:30` |
| Git Commit Base | `20c890d6` (plus Module 2 v3.1 hygiene & harness edits) |
| Scenarios | `baseline`, `hard`, `independent` |
| Random Seeds | 5 seeds: `42, 43, 44, 45, 46` (`seed0 = 42`, `n_seeds = 5`) |
| Corridors Evaluated | 4 offline `FALLBACK_CORRIDORS` (`n=20` blocks = 5 seeds × 4 corridors per scenario) |
| Series Length | 3 years (`1,095` daily observations, anchored at `2023-01-01`) |
| Train / Val / Test Split | `70% / 15% / 15%` chronological (`a = 766`, `b = 930`, `n = 1,095`), test-only scoring |
| Lookback / Horizon | `LOOKBACK = 30` days / `HORIZON = 14` days |
| Rolling-Origin Stride | `5` days (avoids mod-7 weekday aliasing) |
| Refit Cadence | Every `4` test origins (`refit_every = 4`, 8 refit blocks across test span) |
| Neural Update Mode | `finetune` (warm-start, pre-update weights compete in checkpoint selection) |
| Neural Hyperparameters | Initial: `30` epochs, `patience = 8`, `lr = 1e-3`, `pooled_batch_size = 64`; Fine-tune: `10` epochs, `patience = 4`, `lr = 3e-4` |
| Asymmetric Loss / Target $\tau$ | `c_under = 2.0`, `c_over = 1.0` $\Rightarrow$ optimal quantile / expectile $\tau = 2/3 \approx 0.6667$ (target under-prediction rate `33.3%`) |
| Post-Hoc Shift Config | Enabled (`no_shift = false`), `shift_window = 24` origins, `shift_min_n = 5`, realized residuals only (no look-ahead) |
| Pooled & Transfer Config | `pooled = "pooled"`, `emb = "all"`, `emb_ablate = true` (`EMB_LOCO_NAME` deduplicated when identical to `EMB_LOCC_NAME`) |
| Per-Corridor NNs | Skipped (`--no-per-corridor-nn`) — legacy per-corridor models already established as dominated in Studies 2–4 |
| Prophet | Skipped (`--skip-prophet`) — `cmdstanpy` subprocess hit `OSError: [WinError 623]` inside the Windows sandbox; Option B excludes single-corridor-only models from criterion (i) |

### Code Changes Active in This Run (Module 2 v3.1)
1. Fixed legacy `lstm` data leakage (`CorridorDemandDataset(..., train_end)` + 1-horizon purge in `train_corridor_model()`).
2. Seeded local RNGs and fixed `DEFAULT_ANCHOR_DATE = "2026-01-01"` in `demand_pipeline_version3.py`.
3. Changed `train_pooled_forecaster()` default to `use_emb=False` (D-04b) and added `pooled_cal` to `MODEL_CHOICES`.
4. Added optional `shift="quantile"` to `forecast_lightgbm()`.
5. Added the `independent` heterogeneous corridor scenario, `ENS_LGB_CAL`, 3-way Prophet ensembles, and ensemble-level rolling 2/3-quantile shifting in `module2_eval_harness.py`.
6. Verified with `Module2/tests/test_module2.py` + `Module3/test_forecast_pipeline.py`: **11/11 tests passed** (`27.59 s`).

---

## 3. Execution Environment

| Component | Version / Value |
|---|---|
| Operating System | `Windows-11-10.0.26300-SP0` (64-bit AMD64) |
| Python | `3.13.1` (`MSC v.1942 64 bit`) |
| CPU Cores (logical) | `12` |
| GPU / CUDA | `False` (CPU-only execution) |
| PyTorch | `2.9.1+cpu` |
| LightGBM | `4.6.0` |
| NumPy | `2.2.6` |
| Pandas | `2.3.3` |
| SciPy | `1.16.3` |
| scikit-learn | `1.8.0` |
| Matplotlib | `3.10.8` |
| Prophet / cmdstanpy | `1.6.0` / `2.0.0` (installed; skipped inside sandbox due to `WinError 623`) |

---

## 4. Dataset Details

### 4.1 Real Indian Railways Macroeconomic Priors (Source CSVs)
All three files reside in `Module2/` and originate from **Data.gov.in / Ministry of Railways** open statistics. They calibrate commodity-level **growth rates ($g_c$)** and **monthly seasonal multipliers ($S_m$)** — they are **not** daily corridor-level shipment manifests.

| File | Shape / Size | Cleaned Rows | Commodities | Temporal Span | Role |
|---|---|---:|---:|---|---|
| `Railway_Key_Statistics_1950-51_to_2013-14.CSV` | 56 × 29 (8,836 B) | 397 | 10 | 1950–2013 | Log-linear CAGR prior fitting |
| `mothly_Railway_Traffic_Earnings_Freight_Revenue_upto_may_2014.csv` | 11 × 11 (1,181 B) | 100 | 10 | Aug 2013 – May 2014 | Monthly seasonal index (Jun–Jul default to `1.0`) |
| `ramanan2312001_17867751255402272.csv` | 70 × 7 (6,367 B) | 70 | 10 | 2017–2023 | Recent NTKM & earnings growth extension |

### 4.2 Active Corridors in This Run (Offline Fallback)
PostgreSQL + Apache AGE (`localhost:5432`) was offline during the run, so `fetch_chennai_corridors_from_graph()` fell back to the 4 routable Chennai snapshot corridors (`FALLBACK_CORRIDORS`):

| Origin Node | Destination Node | Commodity | Corridor Weight | Fitted Growth Rate ($g_c$) |
|---|---|---|---:|---:|
| `OSM_NODE_261716087` | `OSM_NODE_5311732620` | Container Service | `0.015` | `0.04805` |
| `OSM_NODE_2048191334` | `OSM_NODE_5311732623` | Coal | `0.012` | `0.04984` |
| `OSM_NODE_2605993507` | `OSM_NODE_261716087` | Cement | `0.008` | `0.05448` |
| `OSM_NODE_3725756379` | `OSM_NODE_5311732624` | Foodgrains | `0.007` | `0.03430` |

> **Note:** Because each of the 4 commodities has exactly 1 corridor offline, leave-one-corridor-out (`EMB_LOCO`) and leave-one-commodity-out (`EMB_LOCC`) share identical splits and UNK overrides; their rows in the tables below therefore match identically (and redundant retraining was skipped).

### 4.3 Synthetic Daily Series Generation (`synthesize_series`)
Base formula per day $t$:
$$y_t^{\text{base}} = w_{\text{corridor}} \times 1200 \times \exp(g \cdot t_{\text{years}}) \times S_{\text{month}(t)} \times \text{weekend}(t)$$

| Scenario | Noise & Dynamics | Purpose |
|---|---|---|
| **`baseline`** | Shared weekend factor `0.75`; i.i.d. Gaussian noise $\mathcal{N}(1.0, 0.08)$; 1%/day single-day spike (`0.3×` or `2.5×`). | Stationary best-case sanity check. |
| **`hard`** | Shared weekend factor `0.75`; AR(1) log-noise ($\phi=0.7, \sigma=0.08$); Poisson($2.5$) persistent level shifts ($\sigma=0.25$); 1%/day multi-day episodes (3–10 d, `0.3–0.6×` or `1.5–2.5×`). | Non-stationary stress test with shared dynamics. |
| **`independent`** | **Per-corridor independent parameters:** weekend `U(0.55, 1.05)`, seasonal phase shift `0..11` months, seasonal amplitude `U(0.4, 1.6)`, drift jitter `N(0, 0.04)`, AR(1) $\phi \sim U(0.15, 0.88)$, $\sigma \sim U(0.04, 0.16)$, 50% heavy-tail Student-$t$(df=4), shift rate `U(0.5, 4.0)` with jump SD `U(0.12, 0.35)`, disruption rate `U(0.003, 0.025)`, duration `2..13` d, drop probability `U(0.25, 0.75)`. | True cold-start heterogeneity test preventing shared-generator transfer leakage. |

> **Important limitation:** All metrics in Study 5 are on **synthetic daily series calibrated to macro priors**, not real corridor shipment logs or pre-booking manifests. Real-data backtesting remains open in `yet_to_do.txt` item **2.1**.

---

## 5. Complete Performance Metrics (All 19 Model Rows × 3 Scenarios)

Means over $n=20$ blocks (5 seeds × 4 corridors). **Lower is better** for MAE, nMAE, Asymmetric Cost, Pinball, and Ranks; target **Under-Rate** for `c_under=2, c_over=1` is **`0.333` (33.3%)**.

### 5.1 Scenario: `baseline` (Stationary Shared)

| Model | MAE | nMAE | Bias % | Under-Rate | Asym Cost | nPinball (q=0.67) | Rank MAE | Rank Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble: LightGBM + LSTM pooled+emb+cal | **1.1157** | **0.0905** | -1.50 | 0.534 | 0.0453 | 0.0477 | **3.10** | 7.95 |
| Ensemble: LightGBM + LSTM pooled+cal | 1.1254 | 0.0911 | -0.63 | 0.499 | 0.0447 | 0.0466 | 3.20 | 6.00 |
| LSTM pooled+emb+cal | 1.1213 | 0.0917 | -0.96 | 0.524 | 0.0454 | 0.0475 | 3.55 | 7.60 |
| Ensemble: LightGBM + LSTM pooled | 1.1378 | 0.0922 | -0.91 | 0.513 | 0.0453 | 0.0476 | 4.05 | 6.65 |
| LSTM pooled+cal (no emb) | 1.1567 | 0.0944 | +0.78 | 0.452 | 0.0446 | 0.0459 | 5.35 | 5.50 |
| LightGBM (rolling refit) | 1.1826 | 0.0954 | -2.04 | 0.557 | 0.0478 | 0.0511 | 6.35 | 11.90 |
| LSTM pooled (all corridors) | 1.1942 | 0.0975 | +0.22 | 0.476 | 0.0463 | 0.0484 | 7.05 | 8.45 |
| LSTM+emb+cal zero-shot (LOCC / LOCO) | 1.2578 | 0.1006 | -0.82 | 0.515 | 0.0488 | 0.0517 | 9.20 | 9.35 |
| Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift | 1.2404 | 0.1011 | +3.71 | **0.337** | **0.0435** | **0.0444** | 9.75 | **4.70** |
| Ensemble: LightGBM + LSTM pooled+cal +quantile shift | 1.2635 | 0.1034 | +3.94 | **0.331** | 0.0441 | 0.0451 | 11.15 | 6.10 |
| Ensemble: LightGBM + LSTM pooled +quantile shift | 1.2659 | 0.1036 | +3.79 | 0.343 | 0.0443 | 0.0455 | 11.20 | 6.40 |
| LSTM zero-shot (LOCC, plain) | 1.3439 | 0.1065 | -0.51 | 0.504 | 0.0509 | 0.0541 | 11.20 | 10.70 |
| LightGBM (rolling refit) +expectile shift | 1.3519 | 0.1099 | +3.89 | 0.355 | 0.0471 | 0.0485 | 12.90 | 10.30 |
| LightGBM (rolling refit) +quantile shift | 1.3197 | 0.1076 | +4.10 | 0.336 | 0.0456 | 0.0470 | 13.20 | 9.25 |
| Seasonal Naive (lag=7) | 1.5568 | 0.1253 | -0.17 | 0.512 | 0.0743 | 0.0629 | 15.65 | 16.50 |
| LSTM pooled+emb (no cal) | 1.8145 | 0.1457 | +0.55 | 0.532 | 0.0660 | 0.0719 | 16.90 | 16.35 |
| Naive Persistence | 2.3683 | 0.1882 | +0.39 | 0.501 | 0.1071 | 0.0935 | 18.00 | 17.95 |

### 5.2 Scenario: `hard` (Regime Shifts & Multi-Day Episodes)

| Model | MAE | nMAE | Bias % | Under-Rate | Asym Cost | nPinball (q=0.67) | Rank MAE | Rank Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble: LightGBM + LSTM pooled+cal | 2.2711 | 0.1521 | +0.27 | 0.497 | 0.0924 | 0.0756 | **4.20** | 5.55 |
| Ensemble: LightGBM + LSTM pooled+emb+cal | 2.3297 | 0.1555 | -0.50 | 0.520 | 0.0959 | 0.0786 | 5.10 | 6.60 |
| Ensemble: LightGBM + LSTM pooled | 2.3273 | 0.1550 | +0.34 | 0.481 | 0.0943 | 0.0769 | 5.25 | 7.05 |
| **Ensemble: LightGBM + LSTM pooled+cal +quantile shift** | 2.2363 | **0.1477** | +4.04 | 0.368 | 0.0810 | 0.0671 | 6.55 | 5.20 |
| LightGBM (rolling refit) | 2.2656 | 0.1521 | +0.13 | 0.511 | 0.0932 | 0.0758 | 6.55 | 8.75 |
| **Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift** | **2.2193** | 0.1478 | +4.13 | **0.363** | **0.0806** | **0.0670** | 6.80 | **4.80** |
| LSTM pooled+cal (no emb) | 2.5887 | 0.1693 | +0.41 | 0.482 | 0.1090 | 0.0840 | 8.00 | 8.30 |
| LSTM pooled+emb+cal | 2.7669 | 0.1774 | -1.12 | 0.520 | 0.1182 | 0.0906 | 8.50 | 9.80 |
| Ensemble: LightGBM + LSTM pooled +quantile shift | 2.3188 | 0.1534 | +4.69 | 0.354 | 0.0828 | 0.0689 | 9.15 | 6.80 |
| LSTM+emb+cal zero-shot (LOCC / LOCO) | 2.8727 | 0.1830 | -0.97 | 0.508 | 0.1203 | 0.0931 | 10.20 | 10.25 |
| LSTM pooled (all corridors) | 2.7500 | 0.1786 | +0.55 | 0.464 | 0.1147 | 0.0884 | 11.00 | 10.90 |
| LightGBM (rolling refit) +quantile shift | 2.4701 | 0.1638 | +5.29 | 0.365 | 0.0905 | 0.0731 | 11.25 | 9.00 |
| LightGBM (rolling refit) +expectile shift | 2.6073 | 0.1747 | +6.37 | 0.360 | 0.0968 | 0.0767 | 11.55 | 10.15 |
| Seasonal Naive (lag=7) | 2.4829 | 0.1673 | -0.00 | 0.501 | 0.1315 | 0.0837 | 11.65 | 13.85 |
| LSTM zero-shot (LOCC, plain) | 2.9638 | 0.1895 | +0.42 | 0.471 | 0.1236 | 0.0940 | 13.60 | 12.70 |
| LSTM pooled+emb (no cal) | 3.1283 | 0.2122 | +1.41 | 0.496 | 0.1346 | 0.1038 | 15.70 | 15.10 |
| Naive Persistence | 3.2250 | 0.2170 | +0.65 | 0.489 | 0.1535 | 0.1074 | 15.75 | 15.95 |

### 5.3 Scenario: `independent` (Heterogeneous Corridor Dynamics)

| Model | MAE | nMAE | Bias % | Under-Rate | Asym Cost | nPinball (q=0.67) | Rank MAE | Rank Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble: LightGBM + LSTM pooled+cal | 4.0126 | 0.2179 | +2.49 | 0.452 | 0.1634 | 0.1048 | **6.10** | 6.45 |
| Ensemble: LightGBM + LSTM pooled+emb+cal | 4.1138 | 0.2239 | +3.70 | 0.441 | 0.1668 | 0.1058 | 6.45 | 6.45 |
| **Ensemble: LightGBM + LSTM pooled+emb+cal +quantile shift** | 3.9627 | **0.2012** | +5.56 | **0.352** | 0.1452 | **0.0914** | 6.60 | 6.35 |
| **Ensemble: LightGBM + LSTM pooled+cal +quantile shift** | **3.8102** | 0.2023 | +5.70 | **0.342** | **0.1437** | 0.0917 | 6.65 | **5.80** |
| Ensemble: LightGBM + LSTM pooled | 4.0504 | 0.2172 | +2.57 | 0.449 | 0.1621 | 0.1043 | 7.00 | 6.80 |
| Ensemble: LightGBM + LSTM pooled +quantile shift | 3.9374 | 0.2058 | +5.70 | 0.350 | 0.1484 | 0.0934 | 7.60 | 7.00 |
| LightGBM (rolling refit) | 3.8684 | 0.2074 | +0.07 | 0.512 | 0.1694 | 0.1036 | 7.70 | 9.40 |
| LightGBM (rolling refit) +quantile shift | 4.1715 | 0.2162 | +6.09 | 0.377 | 0.1639 | 0.0979 | 9.75 | 8.80 |
| LSTM pooled+cal (no emb) | 4.8063 | 0.2592 | +4.91 | 0.426 | 0.2047 | 0.1214 | 10.15 | 10.30 |
| LSTM pooled+emb (no cal) | 4.8334 | 0.2632 | +6.07 | 0.414 | 0.2030 | 0.1215 | 10.65 | 9.70 |
| LightGBM (rolling refit) +expectile shift | 4.3100 | 0.2230 | +5.45 | 0.392 | 0.1728 | 0.1024 | 10.80 | 10.25 |
| Naive Persistence | 3.9974 | 0.2263 | -0.60 | 0.497 | 0.2008 | 0.1141 | 11.20 | 13.40 |
| LSTM pooled+emb+cal | 4.9657 | 0.2703 | +7.34 | 0.405 | 0.2138 | 0.1229 | 11.30 | 10.05 |
| LSTM pooled (all corridors) | 4.8018 | 0.2552 | +5.07 | 0.419 | 0.1944 | 0.1191 | 11.40 | 9.60 |
| LSTM+emb+cal zero-shot (LOCC / LOCO) | 5.2936 | 0.2934 | +6.78 | 0.420 | 0.2565 | 0.1354 | 11.75 | 12.30 |
| LSTM zero-shot (LOCC, plain) | 5.1822 | 0.2787 | +4.97 | 0.433 | 0.2265 | 0.1310 | 12.00 | 11.55 |
| Seasonal Naive (lag=7) | 4.0364 | 0.2275 | -0.81 | 0.498 | 0.2189 | 0.1151 | 12.15 | 14.50 |

---

## 6. Option B Decision Gate & Key Paired Wilcoxon Tests

Nemenyi Critical Difference for the ensemble comparison set ($k=9, n=20$): **`CD = 2.687`**.

| Criterion | Unshifted `Ens(LGB + cal)` | Shifted `Ens(LGB + cal + q)` | Shifted `Ens(LGB + emb+cal + q)` |
|---|---|---|---|
| (i) MAE within CD — `hard` | **PASS** (rank `2.90`) | **PASS** (rank `5.15`) | **PASS** (rank `5.30`) |
| (i) MAE within CD — `independent` | **PASS** (rank `3.50`) | **PASS** (rank `4.25`) | **PASS** (rank `4.30`) |
| (i) MAE within CD — `baseline` *(info)* | PASS (rank `3.10`) | Trade-off (rank `8.55`) | Trade-off (rank `7.70`) |
| (ii) `asym_cost` < LightGBM — `baseline` | **PASS** (19/20, $p = 5.7\times10^{-6}$) | **PASS** (19/20, $p = 1.0\times10^{-4}$) | **PASS** (18/20, $p = 1.7\times10^{-4}$) |
| (ii) `asym_cost` < LightGBM — `hard` | FAIL (13/20, $p = 0.143$) | **PASS** (16/20, $p = 0.0023$) | **PASS** (16/20, $p = 0.0017$) |
| (ii) `asym_cost` < LightGBM — `independent` | FAIL (14/20, $p = 0.143$) | **PASS** (14/20, $p = 0.0172$) | **PASS** (13/20, $p = 0.0153$) |
| (iii) `LOCC` < Seasonal Naive — `baseline` | **PASS** (19/20, $p = 5.7\times10^{-6}$) | *(same pooled check)* | *(same pooled check)* |
| (iii) `LOCC` < Seasonal Naive — `hard` | **FAIL** (13/20, $p = 0.571$) | *(same pooled check)* | *(same pooled check)* |
| (iii) `LOCC` < Seasonal Naive — `independent` | **FAIL** (10/20, $p = 0.701$) | *(same pooled check)* | *(same pooled check)* |
| **Overall Verdict** | **NOT PASSED** | **NOT PASSED** | **NOT PASSED** |

---

## 7. Presentation Charts

All charts are rendered at **220 DPI** in `charts/` and can be regenerated with `python Module2/study5_presentation_2026-12-24/generate_charts.py`:

1. **`charts/01_accuracy_vs_cost_overview.png`** — Side-by-side `nMAE` and `Asymmetric Cost` comparison across all three scenarios (★ marks the winner per panel).
2. **`charts/02_quantile_shift_tradeoff.png`** — Arrows showing how rolling 2/3-quantile shifting moves under-prediction rate from ~50% to ~34–37% (near optimal `33.3%`) while reducing asymmetric cost.
3. **`charts/03_cold_start_degradation.png`** — Cold-start (`LOCC`) error and win rate vs. `Seasonal Naive` across `baseline` → `hard` → `independent`, illustrating why gate criterion (iii) failed.
4. **`charts/04_critical_difference_ranks.png`** — Friedman + Nemenyi Critical Difference rankings (`CD = 2.687`) for both MAE and Asymmetric Cost.
5. **`charts/05_distribution_boxplots.png`** — Per-block (20 seeds × corridors) distributions and outliers in `hard` and `independent`.
6. **`charts/06_option_b_gate_scorecard.png`** — Slide-ready green/amber/red executive scorecard summarizing all three Option B criteria.

### Raw Source Artifacts
- `../module2_option_b_out/summary_by_scenario.csv`
- `../module2_option_b_out/results_long.csv`
- `../module2_option_b_out/rank_tests.csv`
- `../module2_option_b_out/run_config.json`
- `../module2_option_b_out/eval_summary.png`
