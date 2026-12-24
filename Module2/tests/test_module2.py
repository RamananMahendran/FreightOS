"""Unit tests for Module 2 demand forecasting pipeline and evaluation harness."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Module2 import demand_pipeline_version3 as m2
from Module2 import forecast_store
from Module2 import module2_eval_harness as harness

CORRIDORS = [
    ("ORIG_A", "DEST_A", "Coal", 0.012),
    ("ORIG_B", "DEST_B", "Cement", 0.008),
    ("ORIG_C", "DEST_C", "Coal", 0.010),
    ("ORIG_D", "DEST_D", "Foodgrains", 0.007),
]
GROWTH = {"Coal": 0.03, "Cement": 0.04, "Foodgrains": 0.02}
SEASONAL = {
    c: {m: 1.0 + 0.1 * np.sin(2 * np.pi * m / 12.0) for m in range(1, 13)}
    for c in GROWTH
}


def _synth_df(n_years: int = 1, seed: int = 42, anchor: str = "2026-01-01") -> pd.DataFrame:
    return m2.synthesize_corridor_series(
        CORRIDORS, GROWTH, SEASONAL, n_years=n_years, seed=seed, anchor_date=anchor
    )


def test_synthesize_is_deterministic_and_anchored():
    df1 = _synth_df(n_years=1, seed=123, anchor="2025-06-30")
    df2 = _synth_df(n_years=1, seed=123, anchor="2025-06-30")
    df3 = _synth_df(n_years=1, seed=124, anchor="2025-06-30")

    pd.testing.assert_frame_equal(df1, df2)
    assert df1["date"].max() == pd.Timestamp("2025-06-30")
    assert len(df1) == len(CORRIDORS) * 365
    assert not np.allclose(df1["tonnage"].to_numpy(), df3["tonnage"].to_numpy())


def test_latest_window_is_strictly_after_last_training_target():
    df = _synth_df(n_years=1)
    key = ("ORIG_A", "DEST_A", "Coal")
    cfg = m2.WindowConfig(lookback=30, horizon=14)
    ds = m2.CorridorDemandDataset(df, key, cfg)
    latest = ds.latest_window()

    assert latest.shape == (cfg.lookback, ds.n_features)
    # Last supervised window X[-1] ends H days before the end of features; latest_window must reach the final day.
    assert np.allclose(latest[-1], ds.features[-1])
    assert not np.allclose(ds.X[-1], latest)


def test_corridor_dataset_train_only_normalization_no_leakage():
    df = _synth_df(n_years=1)
    key = ("ORIG_A", "DEST_A", "Coal")
    cfg = m2.WindowConfig(lookback=30, horizon=14)
    train_end = int(365 * 0.85)

    ds_clean = m2.CorridorDemandDataset(df, key, cfg, train_end=train_end)
    df_perturbed = df.copy()
    mask = (
        (df_perturbed.origin == key[0])
        & (df_perturbed.dest == key[1])
        & (df_perturbed.commodity == key[2])
    )
    idxs = df_perturbed[mask].sort_values("date").index[train_end:]
    df_perturbed.loc[idxs, "tonnage"] = 1e6
    ds_pert = m2.CorridorDemandDataset(df_perturbed, key, cfg, train_end=train_end)

    assert ds_clean.mean == pytest.approx(ds_pert.mean, rel=0, abs=1e-9)
    assert ds_clean.std == pytest.approx(ds_pert.std, rel=0, abs=1e-9)
    train_idx = [i for i, te in enumerate(ds_clean.target_ends) if te <= train_end]
    val_idx = [i for i, ts in enumerate(ds_clean.target_starts) if ts >= train_end]
    assert train_idx and val_idx
    assert max(ds_clean.target_ends[i] for i in train_idx) <= train_end
    assert min(ds_clean.target_starts[i] for i in val_idx) >= train_end
    assert np.allclose(ds_clean.y[train_idx], ds_pert.y[train_idx])


def test_train_corridor_model_reproducible_and_handles_zero_epochs():
    df = _synth_df(n_years=1)
    key = ("ORIG_A", "DEST_A", "Coal")
    m1, ds1 = m2.train_corridor_model(df, key, epochs=2, seed=7)
    m2_mod, ds2 = m2.train_corridor_model(df, key, epochs=2, seed=7)
    assert m1 is not None and m2_mod is not None
    inp = m2.torch.from_numpy(ds1.latest_window()[None].copy())
    m1.eval()
    m2_mod.eval()
    with m2.torch.no_grad():
        assert np.allclose(m1(inp).numpy(), m2_mod(inp).numpy(), atol=1e-6)
    assert ds1.mean == pytest.approx(ds2.mean)

    m0, _ = m2.train_corridor_model(df, key, epochs=0, seed=7)
    assert m0 is not None


def test_pooled_default_use_emb_is_false_and_model_choices():
    sig = inspect.signature(m2.train_pooled_forecaster)
    assert sig.parameters["use_emb"].default is False
    assert {"lstm", "lightgbm", "pooled_cal", "pooled_emb", "ensemble"} <= set(m2.MODEL_CHOICES)

    df = _synth_df(n_years=1)
    for model_name in ("pooled_cal", "pooled_emb", "ensemble"):
        out = m2.forecast_corridors(df, CORRIDORS, model=model_name, epochs=1, seed=11)
        assert len(out) == len(CORRIDORS)
        for arr in out.values():
            assert arr.shape == (m2.HORIZON,)
            assert np.isfinite(arr).all()


def test_default_model_is_shifted_calendar_ensemble():
    assert m2.DEFAULT_MODEL == "ensemble"
    assert m2.DEFAULT_SHIFT == "quantile"
    assert inspect.signature(m2.forecast_corridors).parameters["use_emb"].default is False
    assert inspect.signature(m2.forecast_corridors).parameters["model"].default == "ensemble"

    # Build a panel that steps up sharply in the validation tail so combined residuals are positive.
    dates = pd.date_range("2025-01-01", periods=220, freq="D")
    y = np.concatenate([np.full(170, 10.0), np.full(50, 20.0)])
    rows = [
        {
            "date": d,
            "origin": "O",
            "dest": "D",
            "commodity": "Coal",
            "tonnage": float(val),
            "is_weekend": d.dayofweek >= 5,
            "month": d.month,
            "disrupted": False,
        }
        for d, val in zip(dates, y)
    ]
    df = pd.DataFrame(rows)
    corridors = [("O", "D", "Coal", 0.01)]
    default_out = m2.forecast_corridors(df, corridors, epochs=1, seed=42)
    unshifted_out = m2.forecast_corridors(df, corridors, model="ensemble", shift="none", epochs=1, seed=42)
    key = ("O", "D", "Coal")
    assert default_out[key].shape == unshifted_out[key].shape == (m2.HORIZON,)
    assert np.isfinite(default_out[key]).all()
    assert default_out[key].mean() >= unshifted_out[key].mean()


def test_pooled_forecast_at_origins_matches_single_forecast():
    df = _synth_df(n_years=1)
    panel = m2.build_panel(df, CORRIDORS)
    pooled = m2.train_pooled_forecaster(panel, epochs=1, use_emb=False, verbose=False, seed=11)
    key = ("ORIG_A", "DEST_A", "Coal")
    p = panel[key]
    last_origin = len(p.y) - 1
    batch = pooled.forecast_at_origins(p, [last_origin])
    single = pooled.forecast(p)
    assert batch.shape == (1, m2.HORIZON)
    assert np.allclose(batch[0], single, atol=1e-5)


def test_lightgbm_quantile_shift_responds_to_underprediction():
    dates = pd.date_range("2025-01-01", periods=220, freq="D")
    # Step upward in the final validation tail so residuals (actual - pred) are strongly positive.
    y = np.concatenate([np.full(170, 10.0), np.full(50, 20.0)])
    panel = m2.CorridorPanel(("O", "D", "Coal"), dates, y, 1)
    raw = m2.forecast_lightgbm(panel, seed=42, shift="none")
    shifted = m2.forecast_lightgbm(panel, seed=42, shift="quantile", shift_window=24, shift_min_n=3)
    assert raw.shape == shifted.shape == (m2.HORIZON,)
    assert np.isfinite(shifted).all()
    assert shifted.mean() >= raw.mean()


def test_save_forecasted_cargos_atomic_and_isolated(tmp_path):
    orig_target = forecast_store.FORECAST_FILE
    out = tmp_path / "forecasted_cargos.json"
    cargos = m2.to_module3_cargo_format(
        ("ORIG_A", "DEST_A", "Coal"), np.linspace(10.0, 23.0, m2.HORIZON), pd.Timestamp("2026-01-01")
    )
    m2.save_forecasted_cargos(cargos, filepath=out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert len(loaded) == m2.HORIZON
    assert loaded[0]["due_date"] == "2026-01-02"
    assert loaded[0]["priority"] == 0.8
    assert forecast_store.FORECAST_FILE == orig_target


def test_harness_independent_scenario_heterogeneity_and_determinism():
    s1 = harness.synthesize_series(CORRIDORS, GROWTH, SEASONAL, "independent", seed=99, n_years=2)
    s2 = harness.synthesize_series(CORRIDORS, GROWTH, SEASONAL, "independent", seed=99, n_years=2)
    assert set(s1.keys()) == set(s2.keys())
    wknd_ratios = []
    for k in s1:
        dates, y1 = s1[k]
        _, y2 = s2[k]
        assert np.array_equal(y1, y2)
        assert np.isfinite(y1).all() and (y1 >= 0.0).all()
        dow = dates.dayofweek.to_numpy()
        wknd_ratios.append(float(y1[dow >= 5].mean() / max(y1[dow < 5].mean(), 1e-9)))
    # Independent corridors should exhibit distinct empirical weekend ratios.
    assert np.std(wknd_ratios) > 0.02


def test_rolling_posthoc_shift_has_no_lookahead():
    H = 4
    o_val = [10, 15, 20, 25, 30, 35, 40]
    o_te = [50, 55, 60, 65]
    pred_val = np.zeros((len(o_val), H))
    act_val = np.ones((len(o_val), H))
    pred_te = np.zeros((len(o_te), H))
    act_te_a = np.ones((len(o_te), H))
    act_te_b = act_te_a.copy()
    act_te_b[1:, :] = 1000.0  # perturb future realized targets

    sh_a = harness.rolling_posthoc_shift(pred_val, act_val, o_val, pred_te, act_te_a, o_te, "quantile", 24, 3)
    sh_b = harness.rolling_posthoc_shift(pred_val, act_val, o_val, pred_te, act_te_b, o_te, "quantile", 24, 3)
    # Origin index 0 (and index 1 for horizons where origin 50 isn't yet realized) must be unaffected.
    assert np.allclose(sh_a[0], sh_b[0])
    assert sh_a[0].mean() == pytest.approx(1.0)


def test_pinball_loss_exact_value():
    pred = m2.torch.tensor([10.0, 10.0])
    target = m2.torch.tensor([13.0, 7.0])
    # Under by 3 => (2/3)*3 = 2.0; over by 3 => (1/3)*3 = 1.0; mean = 1.5
    assert m2.pinball_loss(pred, target, tau=2.0 / 3.0).item() == pytest.approx(1.5, abs=1e-6)


def test_cold_start_fallback_routes_short_corridors():
    assert "cold_start" in m2.MODEL_CHOICES
    df = _synth_df(n_years=1)
    # Truncate ORIG_D to 50 days (uses RevIN+SN-Res+Hedge) and ORIG_C to 14 days (uses Seasonal Naive)
    keep_c = df[(df.origin == "ORIG_C")].sort_values("date").tail(14)
    keep_d = df[(df.origin == "ORIG_D")].sort_values("date").tail(50)
    mixed = pd.concat([df[~df.origin.isin(["ORIG_C", "ORIG_D"])], keep_c, keep_d], ignore_index=True)

    out = m2.forecast_corridors(mixed, CORRIDORS, model="ensemble", epochs=1, seed=17, cold_start_days=90)
    assert set(out.keys()) == {(o, d, c) for o, d, c, _ in CORRIDORS}
    for arr in out.values():
        assert arr.shape == (m2.HORIZON,)
        assert np.isfinite(arr).all()
        assert (arr >= 0.0).all()

    # Very short corridor (14 days < LOOKBACK=30) must exactly match Seasonal Naive (lag=7)
    sn_c = m2._seasonal_naive_at(keep_c.sort_values("date")["tonnage"].to_numpy(), 13)
    assert np.allclose(out[("ORIG_C", "DEST_C", "Coal")], sn_c)

    # All-cold panel falls back cleanly to Seasonal Naive without crashing
    short_only = mixed[mixed.origin.isin(["ORIG_C", "ORIG_D"])]
    short_corrs = [c for c in CORRIDORS if c[0] in ("ORIG_C", "ORIG_D")]
    out_all_cold = m2.forecast_corridors(short_only, short_corrs, model="ensemble", epochs=1, cold_start_days=90)
    assert np.allclose(out_all_cold[("ORIG_C", "DEST_C", "Coal")], sn_c)

    # Explicit model='cold_start' works end-to-end
    out_cs = m2.forecast_corridors(mixed, CORRIDORS, model="cold_start", epochs=1, seed=17, cold_start_days=90)
    assert len(out_cs) == len(CORRIDORS)
    assert all(arr.shape == (m2.HORIZON,) and np.isfinite(arr).all() for arr in out_cs.values())


def test_harness_add_ensembles_includes_cal_and_three_way():
    pn = "Prophet (additive)"
    arr = {
        harness.LGB_NAME: np.full((3, 14), 10.0),
        pn: np.full((3, 14), 16.0),
        harness.POOLED_NAME: np.full((3, 14), 20.0),
        harness.EMB_NOEMB_NAME: np.full((3, 14), 13.0),
        harness.EMB_NAME: np.full((3, 14), 22.0),
    }
    added = harness.add_ensembles(arr, {"additive": pn})
    assert harness.ENS_LGB_CAL in added
    assert harness.ENS_LGB_PROPHET_CAL in added
    assert harness.ENS_LGB_PROPHET_EMB in added
    assert np.allclose(arr[harness.ENS_LGB_CAL], 11.5)
    assert np.allclose(arr[harness.ENS_LGB_PROPHET_CAL], 13.0)
    assert np.allclose(arr[harness.ENS_LGB_PROPHET_EMB], 16.0)
