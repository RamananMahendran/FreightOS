"""
FreightOS Module 2: Cognitive Demand & Predictive Analytics Engine  (v3)
Integrates Indian Railways historical freight statistics with Apache AGE
Topological Gravity Ranking for corridor candidate selection.

v3 changes vs v2
----------------
* BUG FIX: v2 forecast from `dataset.X[-1]`, the last window that still had known
  targets, so the emitted "next 14 days" were really a stale re-prediction of the 14
  days already observed. v3 builds the inference window from the most recent
  LOOKBACK days (`latest_window`).
* NEW pooled model with commodity embeddings + known-future calendar covariates
  (`CommodityCovariateLSTM`): one network over ALL corridors; an UNK embedding
  (trained via embedding dropout) lets it score a corridor/commodity it never saw.
* NEW per-corridor direct multi-horizon LightGBM.
* NEW equal-weight ENSEMBLE of LightGBM and the pooled embedding LSTM.
* Model choice: generate_module2_cargos(model=...) / --model
    lstm        legacy per-corridor single-layer LSTM (v2 behaviour, bugs fixed)
    lightgbm    per-corridor direct LightGBM (optional --shift quantile, D-07)
    pooled_cal  pooled LSTM + calendar covariates (use_emb=False, D-04b default)
    pooled_emb  pooled LSTM + commodity embedding + calendar covariates
    ensemble    0.5 * lightgbm + 0.5 * pooled (calendar-only unless --use-emb)
* All training paths normalise with TRAIN-split statistics only and purge one
  horizon between train and validation targets (fixed for legacy lstm in v3.1).
* Data synthesis uses an explicit seeded RNG and fixed anchor date by default.

PRODUCTION MODEL (legacy path): Single-layer LSTM (hidden_size=64), Cost-Matrix loss
with underestimate_penalty=2.0, 6 input features including lag-7/lag-14 shortcuts,
and best-validation-MAE checkpoint tracking.
"""

import os
import re
import math
import random
import copy
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from dataclasses import dataclass
import json
from typing import List, Tuple, Dict

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# --- Path Configurations ---
MODULE2_DIR = Path(__file__).resolve().parent
if str(MODULE2_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE2_DIR.parent))

from Module2 import forecast_store

ANNUAL_CSV = os.getenv("ANNUAL_CSV", MODULE2_DIR / "Railway_Key_Statistics_1950-51_to_2013-14.CSV")
MONTHLY_CSV = os.getenv("MONTHLY_CSV", MODULE2_DIR / "mothly_Railway_Traffic_Earnings_Freight_Revenue_upto_may_2014.csv")
RECENT_CSV = os.getenv("RECENT_CSV", MODULE2_DIR / "ramanan2312001_17867751255402272.csv")

# --- Robust DB Module Import Resolution ---
DB_MODULE_AVAILABLE = False
MODULE1_DIR = MODULE2_DIR.parent / "Module1"

if str(MODULE1_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE1_DIR))

try:
    from db import execute_cypher
    DB_MODULE_AVAILABLE = True
    print(f"✅ Successfully linked db.py from: {MODULE1_DIR}")
except Exception as e:
    print(f"⚠️ Failed to import db.py: {type(e).__name__} - {e}")
    print("   Falling back to static default corridors.")

COMMODITY_MAP = {
    "annual": {
        "Cement": "Cement",
        "Food grains": "Foodgrains",
        "Fertilisers": "Fertilizers",
        "Mineral oil (P.O.L.)": "Petroleum, Oil and Lubricant",
        "COAL for- Total Rev.Coal": "Coal",
        "Container Services- Total": "Container Service",
        "Raw mat. for steel plants": "Raw Material for Steel Plants",
        "Pig iron & finished steel- Total": "Pig Iron and Finished Steel",
        "Iron ore- Total": "Iron Ore",
        "Other Goods": "Others",
    },
    "monthly": {
        "Cement": "Cement",
        "Foodgrains": "Foodgrains",
        "Fertilizers": "Fertilizers",
        "Petroleum, Oil and Lubricant": "Petroleum, Oil and Lubricant",
        "Coal": "Coal",
        "Container Service": "Container Service",
        "Raw Material for Steel Plants": "Raw Material for Steel Plants",
        "Pig Iron and Finished Steel": "Pig Iron and Finished Steel",
        "Iron Ore and Steel": "Iron Ore",
        "Others": "Others",
    },
    "recent": {
        "Cement": "Cement",
        "Food grains": "Foodgrains",
        "Fertilizers": "Fertilizers",
        "Mineral oil ( POL )": "Petroleum, Oil and Lubricant",
        "Coal": "Coal",
        "Container Services": "Container Service",
        "Raw material for steel plants except iron ore": "Raw Material for Steel Plants",
        "Pig Iron and finished steel": "Pig Iron and Finished Steel",
        "Iron ore": "Iron Ore",
        "Balance other goods": "Others",
    },
}

# Offline demand must be routable with the bundled Chennai network.
FALLBACK_CORRIDORS = [
    ("OSM_NODE_261716087", "OSM_NODE_5311732620", "Container Service", 0.015),
    ("OSM_NODE_2048191334", "OSM_NODE_5311732623", "Coal", 0.012),
    ("OSM_NODE_2605993507", "OSM_NODE_261716087", "Cement", 0.008),
    ("OSM_NODE_3725756379", "OSM_NODE_5311732624", "Foodgrains", 0.007),
]

# ---------------------------------------------------------------------------
# Stage 1: Load & Clean Real Indian Railways Datasets
# ---------------------------------------------------------------------------

def _clean_numeric(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.upper() == "NA" or s == "":
        return np.nan
    match = re.match(r"^-?\d+(\.\d+)?", s)
    return float(match.group()) if match else np.nan

def load_annual_dataset() -> pd.DataFrame:
    df = pd.read_csv(ANNUAL_CSV)
    df["Year"] = df["Year"].astype(str).str.extract(r"(\d{4})")[0].astype(int)
    records = []
    for annual_col, canonical in COMMODITY_MAP["annual"].items():
        if annual_col not in df.columns:
            continue
        for _, row in df.iterrows():
            val = _clean_numeric(row[annual_col])
            if not np.isnan(val):
                records.append({"year": row["Year"], "commodity": canonical, "value": val})
    return pd.DataFrame(records)

def load_recent_dataset() -> pd.DataFrame:
    df = pd.read_csv(RECENT_CSV)
    df.columns = [c.strip() for c in df.columns]
    tonnes_col = [c for c in df.columns if c.startswith("Tonnes Originating")][0]
    ntkm_col = [c for c in df.columns if c.startswith("Net Tonne Kilometers")][0]
    earnings_col = [c for c in df.columns if c.startswith("Earnings")][0]

    records = []
    for _, row in df.iterrows():
        commodity_raw = str(row["Commodity Or Commodity Group"]).strip()
        canonical = COMMODITY_MAP["recent"].get(commodity_raw)
        if canonical is None:
            continue
        year = int(re.search(r"(\d{4})", str(row["Year"])).group(1))
        records.append({
            "year": year,
            "commodity": canonical,
            "tonnes_million": _clean_numeric(row[tonnes_col]),
            "ntkm_million": _clean_numeric(row[ntkm_col]),
            "earnings_crore": _clean_numeric(row[earnings_col]),
        })
    return pd.DataFrame(records)

def load_monthly_dataset() -> pd.DataFrame:
    df = pd.read_csv(MONTHLY_CSV)
    df.columns = [c.strip() for c in df.columns]
    month_cols = [c for c in df.columns if c != "Particulars"]

    records = []
    for _, row in df.iterrows():
        commodity_raw = str(row["Particulars"]).strip()
        canonical = COMMODITY_MAP["monthly"].get(commodity_raw)
        if canonical is None:
            continue
        for col in month_cols:
            month_str, year_str = col.strip().split("-")
            val = _clean_numeric(row[col])
            if not np.isnan(val):
                records.append({
                    "year": int(year_str), "month": int(month_str),
                    "commodity": canonical, "value": val
                })
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Stage 2 & 3: Fit Growth Rates and Monthly Seasonal Indices
# ---------------------------------------------------------------------------

def fit_commodity_growth_rates(annual_df: pd.DataFrame, recent_df: pd.DataFrame = None) -> dict:
    combined = annual_df.copy()
    if recent_df is not None and not recent_df.empty:
        extra = recent_df[["year", "commodity", "ntkm_million"]].rename(
            columns={"ntkm_million": "value"}
        ).dropna()
        combined = pd.concat([combined, extra], ignore_index=True)

    growth_rates = {}
    for commodity, group in combined.groupby("commodity"):
        group = group.sort_values("year")
        years = group["year"].values.astype(float)
        values = np.clip(group["value"].values.astype(float), 1e-6, None)
        if len(years) < 5:
            growth_rates[commodity] = 0.03
            continue
        b, _ = np.polyfit(years, np.log(values), 1)
        growth_rates[commodity] = float(np.clip(b, -0.05, 0.15))
    return growth_rates

def fit_monthly_seasonal_index(monthly_df: pd.DataFrame) -> dict:
    seasonal = {}
    for commodity, group in monthly_df.groupby("commodity"):
        monthly_mean = group.groupby("month")["value"].mean()
        overall_mean = monthly_mean.mean()
        index = (monthly_mean / overall_mean).to_dict()
        seasonal[commodity] = {m: index.get(m, 1.0) for m in range(1, 13)}
    return seasonal

# ---------------------------------------------------------------------------
# Stage 3.5: Meaningful Hub-Degree & Gravity-Ranked Corridor Selection
# ---------------------------------------------------------------------------

def fetch_chennai_corridors_from_graph(n_corridors: int = 8, seed: int = RANDOM_SEED) -> list:
    """Ranks candidate station pairs by topological gravity (degree product + distance span)."""
    CHENNAI_SHARE_OF_NATIONAL = 0.02
    rng = random.Random(seed)

    if not DB_MODULE_AVAILABLE:
        print("  ⚠️ db.py not importable -- using fallback corridors.")
        return FALLBACK_CORRIDORS[:n_corridors]

    hub_degree_query = """
        MATCH (s:Station)-[r]-()
        WHERE s.name IS NOT NULL AND NOT s.name STARTS WITH 'Node_'
        RETURN s.id, s.name, count(r) as degree, s.latitude, s.longitude
    """
    try:
        hub_rows = execute_cypher(
            hub_degree_query,
            cols=["id agtype", "name agtype", "deg agtype", "lat agtype", "lon agtype"]
        )
    except Exception as e:
        print(f"  ⚠️ Hub degree query failed ({e}) -- using fallback corridors.")
        return FALLBACK_CORRIDORS[:n_corridors]

    if not hub_rows:
        return FALLBACK_CORRIDORS[:n_corridors]

    station_hubs = {}
    for row in hub_rows:
        st_id = str(row[0]).strip('"')
        st_name = str(row[1]).strip('"')
        deg = int(row[2]) if row[2] is not None else 1
        lat = float(row[3]) if row[3] is not None else 0.0
        lon = float(row[4]) if row[4] is not None else 0.0
        station_hubs[st_id] = {"name": st_name, "degree": deg, "lat": lat, "lon": lon}

    def _dist_km(lat1, lon1, lat2, lon2):
        r = 6371.0
        dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
        return r * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

    candidate_pairs = []
    hub_ids = list(station_hubs.keys())

    for i in range(len(hub_ids)):
        for j in range(i + 1, len(hub_ids)):
            u, v = hub_ids[i], hub_ids[j]
            s1, s2 = station_hubs[u], station_hubs[v]
            d_km = _dist_km(s1["lat"], s1["lon"], s2["lat"], s2["lon"])
            
            if 10.0 <= d_km <= 120.0:
                gravity_score = (math.sqrt(s1["degree"] * s2["degree"])) * math.log(1.0 + d_km)
                candidate_pairs.append((gravity_score, u, s1["name"], v, s2["name"], d_km))

    candidate_pairs.sort(key=lambda x: x[0], reverse=True)
    if not candidate_pairs:
        return FALLBACK_CORRIDORS[:n_corridors]

    try:
        recent_df = load_recent_dataset()
        latest = recent_df[recent_df["year"] == recent_df["year"].max()]
        tot = latest["earnings_crore"].sum()
        commodity_shares = dict(zip(latest["commodity"], latest["earnings_crore"] / tot))
    except Exception:
        commodity_shares = {c: 0.11 for c in ["Coal", "Cement", "Foodgrains", "Fertilizers", "Container Service"]}

    commodities = list(commodity_shares.keys())
    weights = list(commodity_shares.values())

    selected_corridors = []
    print(f"📊 Top {n_corridors} Corridors Ranked by Hub Degree Gravity:")
    for score, s1_id, s1_name, s2_id, s2_name, d_km in candidate_pairs[:n_corridors]:
        comm = rng.choices(commodities, weights=weights, k=1)[0]
        share = commodity_shares.get(comm, 0.1)
        corridor_weight = share * CHENNAI_SHARE_OF_NATIONAL
        selected_corridors.append((s1_id, s2_id, comm, corridor_weight))
        print(f"  • {s1_name} <──({d_km:.1f} km, Score: {score:.2f})──> {s2_name} | Assigned: [{comm}]")

    return selected_corridors

# ---------------------------------------------------------------------------
# Stage 4: Synthesize Daily Time-Series Demand
# ---------------------------------------------------------------------------

DEFAULT_ANCHOR_DATE = "2026-01-01"


def synthesize_corridor_series(
    corridors: list,
    growth_rates: dict,
    seasonal_index: dict,
    n_years: int = 3,
    seed: int = RANDOM_SEED,
    anchor_date: str | pd.Timestamp | None = DEFAULT_ANCHOR_DATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_date = (
        pd.Timestamp(anchor_date).normalize()
        if anchor_date is not None
        else pd.Timestamp.today().normalize()
    )
    periods = 365 * n_years
    dates = pd.date_range(end_date - pd.Timedelta(days=periods - 1), periods=periods, freq="D")
    base_year = dates[0].year

    records = []
    for origin, dest, commodity, corridor_weight in corridors:
        g_rate = growth_rates.get(commodity, 0.03)
        s_index = seasonal_index.get(commodity, {m: 1.0 for m in range(1, 13)})
        base_tonnage = 1200.0

        for d in dates:
            years_elapsed = (d.year + d.month / 12.0) - base_year
            trend = base_tonnage * math.exp(g_rate * years_elapsed)
            seasonal_mult = s_index.get(d.month, 1.0)
            weekday_mult = 0.75 if d.dayofweek >= 5 else 1.0

            noise = float(rng.normal(loc=1.0, scale=0.08))
            disruption = 1.0
            if float(rng.random()) < 0.01:
                disruption = float(rng.choice([0.3, 2.5]))

            tonnage = max(0.0, corridor_weight * trend * seasonal_mult * weekday_mult * noise * disruption)
            records.append({
                "date": d, "origin": origin, "dest": dest, "commodity": commodity,
                "tonnage": tonnage, "is_weekend": d.dayofweek >= 5,
                "month": d.month, "disrupted": disruption != 1.0,
            })
    return pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Stage 5: Production LSTM Forecaster with Cost-Matrix Loss
# ---------------------------------------------------------------------------

PRODUCTION_HIDDEN_SIZE = 64
PRODUCTION_NUM_LAYERS = 1
PRODUCTION_UNDERESTIMATE_PENALTY = 2.0
PRODUCTION_LOOKBACK = 30
MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 8

class CostMatrixLoss(nn.Module):
    def __init__(self, underestimate_penalty: float = PRODUCTION_UNDERESTIMATE_PENALTY):
        super().__init__()
        self.underestimate_penalty = underestimate_penalty

    def forward(self, y_pred, y_actual):
        error = y_actual - y_pred
        weight = torch.where(error > 0, self.underestimate_penalty, 1.0)
        return torch.mean(weight * error ** 2)

class DemandLSTM(nn.Module):
    """Single-layer LSTM forecaster."""
    def __init__(self, n_features: int = 6, hidden_size: int = PRODUCTION_HIDDEN_SIZE,
                 num_layers: int = PRODUCTION_NUM_LAYERS, horizon: int = 14):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.head(h_n[-1])

@dataclass
class WindowConfig:
    lookback: int = PRODUCTION_LOOKBACK
    horizon: int = 14

class CorridorDemandDataset(Dataset):
    def __init__(
        self,
        series_df: pd.DataFrame,
        corridor_key: tuple,
        cfg: WindowConfig,
        train_end: int | None = None,
    ):
        origin, dest, commodity = corridor_key
        sub = series_df[
            (series_df.origin == origin) & (series_df.dest == dest) & (series_df.commodity == commodity)
        ].sort_values("date").reset_index(drop=True)

        tonnage = sub["tonnage"].values.astype(np.float32)
        self.n_obs = len(tonnage)
        self.train_end = self.n_obs if train_end is None else max(1, min(int(train_end), self.n_obs))
        fit_slice = tonnage[:self.train_end]
        self.mean, self.std = float(fit_slice.mean()), float(fit_slice.std() + 1e-6)
        tonnage_norm = (tonnage - self.mean) / self.std

        dow = sub["date"].dt.dayofweek.values.astype(np.float32) / 6.0
        month_sin = np.sin(2 * np.pi * sub["month"].values / 12).astype(np.float32)
        month_cos = np.cos(2 * np.pi * sub["month"].values / 12).astype(np.float32)
        
        # Lag-7 and Lag-14 weekly autoregressive shortcuts
        lag7 = np.roll(tonnage_norm, 7); lag7[:7] = tonnage_norm[0]
        lag14 = np.roll(tonnage_norm, 14); lag14[:14] = tonnage_norm[0]

        features = np.stack([tonnage_norm, dow, month_sin, month_cos, lag7, lag14], axis=1)
        self.n_features = features.shape[1]
        self.features = features.astype(np.float32)
        self.lookback = cfg.lookback
        self.horizon = cfg.horizon

        self.X, self.y = [], []
        self.target_starts, self.target_ends = [], []
        for i in range(len(features) - cfg.lookback - cfg.horizon + 1):
            self.X.append(features[i:i + cfg.lookback])
            t_start = i + cfg.lookback
            t_end = t_start + cfg.horizon
            self.y.append(tonnage_norm[t_start:t_end])
            self.target_starts.append(t_start)
            self.target_ends.append(t_end)
        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

    def latest_window(self) -> np.ndarray:
        """Most recent LOOKBACK days -> input for forecasting the NEXT horizon (fixes v2 stale-window bug)."""
        return self.features[-self.lookback:]

    def denormalize(self, arr):
        return arr * self.std + self.mean

def train_corridor_model(
    series_df: pd.DataFrame,
    corridor_key: tuple,
    epochs: int = MAX_EPOCHS,
    val_frac: float = 0.15,
    seed: int = RANDOM_SEED,
):
    """Trains LSTM forecaster with train-only scaling, one-horizon purge, and best-val-MAE checkpoint."""
    cfg = WindowConfig()
    origin, dest, commodity = corridor_key
    n_rows = int(
        (
            (series_df.origin == origin)
            & (series_df.dest == dest)
            & (series_df.commodity == commodity)
        ).sum()
    )
    if n_rows < cfg.lookback + cfg.horizon + 10:
        return None, None

    train_end = int(n_rows * (1.0 - val_frac))
    dataset = CorridorDemandDataset(series_df, corridor_key, cfg, train_end=train_end)
    # Purge one full horizon: train targets end strictly before train_end; val targets start at/after train_end.
    train_idx = [i for i, te in enumerate(dataset.target_ends) if te <= train_end]
    val_idx = [i for i, ts in enumerate(dataset.target_starts) if ts >= train_end]
    if not train_idx or not val_idx:
        return None, None

    train_ds = torch.utils.data.Subset(dataset, train_idx)
    val_ds = torch.utils.data.Subset(dataset, val_idx)
    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, generator=dl_gen)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    torch.manual_seed(seed)
    model = DemandLSTM(n_features=dataset.n_features, horizon=cfg.horizon)
    loss_fn = CostMatrixLoss(underestimate_penalty=PRODUCTION_UNDERESTIMATE_PENALTY)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_mae = float("inf")
    best_epoch = -1
    best_state = None
    epochs_since_improve = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= max(1, len(train_ds))

        model.eval()
        val_loss, mae_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * xb.size(0)
                pred_dn = dataset.denormalize(pred.numpy())
                yb_dn = dataset.denormalize(yb.numpy())
                mae_sum += np.abs(pred_dn - yb_dn).sum()
                n += pred_dn.size
        val_loss /= max(1, len(val_ds))
        val_mae = mae_sum / max(1, n)

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"    Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.3f}")

        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= EARLY_STOP_PATIENCE:
                print(f"    Early stopped at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"    Using best checkpoint from epoch {best_epoch} (val_mae={best_val_mae:.3f})")
    return model, dataset

# ---------------------------------------------------------------------------
# Stage 5b (v3): Pooled commodity-embedding LSTM, LightGBM, ensemble
# ---------------------------------------------------------------------------

HORIZON = 14
CAL_DIM = 7
# Stable commodity ids from the canonical map; 0 is reserved for UNK (unseen commodity).
COMMODITIES = sorted(set(COMMODITY_MAP["annual"].values()))
COMMODITY_INDEX = {c: i + 1 for i, c in enumerate(COMMODITIES)}
N_COMMODITY_IDS = len(COMMODITIES) + 1
LGB_MIN_T = 29  # first origin with a full 30-day feature history


def calendar_covariates(dates: pd.DatetimeIndex) -> np.ndarray:
    """Known-in-advance calendar features for every date -> (n, CAL_DIM).
    [weekend, sin/cos(day-of-week), sin/cos(day-of-year, 1st + 2nd harmonic)].
    Extend here (e.g. Indian public holidays) without touching the model."""
    dow = np.asarray(dates.dayofweek, dtype=float)
    doy = np.asarray(dates.dayofyear, dtype=float)
    return np.stack([
        (dow >= 5).astype(float),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25),
    ], axis=1).astype(np.float32)


def build_past_features(yn: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Same 6 features as the legacy model: [y_norm, dow, sin/cos(month), lag7, lag14]."""
    m = np.asarray(dates.month, dtype=float)
    lag7 = np.concatenate([np.full(7, yn[0]), yn[:-7]])
    lag14 = np.concatenate([np.full(14, yn[0]), yn[:-14]])
    return np.stack([yn, np.asarray(dates.dayofweek, dtype=float) / 6.0, np.sin(2 * np.pi * m / 12),
                     np.cos(2 * np.pi * m / 12), lag7, lag14], axis=1).astype(np.float32)


class CommodityCovariateLSTM(nn.Module):
    """Pooled direct multi-horizon forecaster.
      encoder : LSTM over the past window; the commodity embedding is appended to every step
      decoder : shared MLP applied per horizon step on [encoder state, embedding,
                calendar covariates of THAT future day, relative horizon position]
    Embedding dropout replaces the commodity id by UNK (0) during training so the model
    learns a generic fallback for corridors/commodities it has never seen.
    use_emb / use_cal switches exist for ablations."""

    def __init__(self, n_past_feats: int = 6, n_cal: int = CAL_DIM, n_ids: int = N_COMMODITY_IDS,
                 emb_dim: int = 8, hidden: int = PRODUCTION_HIDDEN_SIZE, horizon: int = HORIZON,
                 emb_dropout: float = 0.15, use_emb: bool = True, use_cal: bool = True):
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb_dim)
        self.lstm = nn.LSTM(n_past_feats + emb_dim, hidden, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(hidden + emb_dim + n_cal + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        self.emb_dropout, self.use_emb, self.use_cal, self.horizon = emb_dropout, use_emb, use_cal, horizon
        self.register_buffer("hpos", torch.linspace(0.0, 1.0, horizon))

    def forward(self, x, cid, cal):
        B, L, _ = x.shape
        H = self.horizon
        if not self.use_emb:
            cid = torch.zeros_like(cid)
        elif self.training and self.emb_dropout > 0:
            cid = torch.where(torch.rand(B, device=cid.device) < self.emb_dropout, torch.zeros_like(cid), cid)
        if not self.use_cal:
            cal = torch.zeros_like(cal)
        e = self.emb(cid)                                              # (B, E)
        _, (h_n, _) = self.lstm(torch.cat([x, e[:, None, :].expand(B, L, -1)], dim=-1))
        h = h_n[-1]                                                    # (B, hidden)
        z = torch.cat([h[:, None, :].expand(B, H, -1), e[:, None, :].expand(B, H, -1), cal,
                       self.hpos[None, :, None].expand(B, H, 1)], dim=-1)
        return self.dec(z).squeeze(-1)                                 # (B, H)


@dataclass
class CorridorPanel:
    key: tuple
    dates: pd.DatetimeIndex
    y: np.ndarray
    cid: int


def build_panel(series_df: pd.DataFrame, corridors: list) -> Dict[tuple, CorridorPanel]:
    panel = {}
    for origin, dest, commodity, _ in corridors:
        sub = series_df[(series_df.origin == origin) & (series_df.dest == dest) &
                        (series_df.commodity == commodity)].sort_values("date")
        key = (origin, dest, commodity)
        panel[key] = CorridorPanel(key, pd.DatetimeIndex(sub["date"].values),
                                   sub["tonnage"].values.astype(np.float64),
                                   COMMODITY_INDEX.get(commodity, 0))
    return panel


def _windows(feats, yn, cal, cid, origins, L=PRODUCTION_LOOKBACK, H=HORIZON):
    X = np.stack([feats[t - L + 1:t + 1] for t in origins]).astype(np.float32)
    C = np.stack([cal[t + 1:t + 1 + H] for t in origins]).astype(np.float32)
    Y = np.stack([yn[t + 1:t + 1 + H] for t in origins]).astype(np.float32)
    return (torch.from_numpy(X), torch.full((len(origins),), cid, dtype=torch.long),
            torch.from_numpy(C)), torch.from_numpy(Y)


class PooledForecaster:
    """Trained pooled model + per-corridor normalisation; forecasts the NEXT horizon."""

    def __init__(self, model, stats):
        self.model, self.stats = model, stats

    def forecast(self, p: CorridorPanel, cid_override: int = None) -> np.ndarray:
        mu, sd = self.stats[p.key]
        yn = (p.y - mu) / sd
        future = pd.date_range(p.dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        cal_ext = calendar_covariates(p.dates.append(future))
        X = torch.from_numpy(build_past_features(yn, p.dates)[-PRODUCTION_LOOKBACK:][None].copy())
        C = torch.from_numpy(cal_ext[len(p.dates):len(p.dates) + HORIZON][None].copy())
        cid = torch.tensor([p.cid if cid_override is None else cid_override], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            return self.model(X, cid, C).numpy().flatten() * sd + mu

    def forecast_at_origins(
        self, p: CorridorPanel, origins: List[int], cid_override: int = None
    ) -> np.ndarray:
        """Batch-forecast HORIZON days ahead at each historical origin index -> (len(origins), HORIZON)."""
        if not origins:
            return np.empty((0, HORIZON), dtype=np.float64)
        mu, sd = self.stats[p.key]
        yn = (p.y - mu) / sd
        feats = build_past_features(yn, p.dates)
        future = pd.date_range(p.dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        cal = calendar_covariates(p.dates.append(future))
        X = torch.from_numpy(
            np.stack([feats[t - PRODUCTION_LOOKBACK + 1:t + 1] for t in origins]).astype(np.float32)
        )
        C = torch.from_numpy(
            np.stack([cal[t + 1:t + 1 + HORIZON] for t in origins]).astype(np.float32)
        )
        cid_val = p.cid if cid_override is None else cid_override
        cid = torch.full((len(origins),), cid_val, dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            return self.model(X, cid, C).numpy() * sd + mu


def train_pooled_forecaster(
    panel: Dict[tuple, CorridorPanel],
    epochs: int = MAX_EPOCHS,
    batch_size: int = 64,
    val_frac: float = 0.15,
    use_emb: bool = False,
    use_cal: bool = True,
    verbose: bool = True,
    seed: int = RANDOM_SEED,
) -> PooledForecaster:
    """One model over all corridors. Chronological split per corridor, one-horizon purge,
    train-split normalisation, best-val-MAE checkpoint restored.
    Defaults to use_emb=False (calendar-only) per Study 4 / decision D-04b."""
    L, H = PRODUCTION_LOOKBACK, HORIZON
    stats, tr, va = {}, [], []
    for key, p in panel.items():
        n = len(p.y)
        a = int(n * (1 - val_frac))
        mu, sd = float(p.y[:a].mean()), float(p.y[:a].std() + 1e-6)
        stats[key] = (mu, sd)
        yn = (p.y - mu) / sd
        feats, cal = build_past_features(yn, p.dates), calendar_covariates(p.dates)
        tr.append(_windows(feats, yn, cal, p.cid, list(range(L - 1, a - H))))
        va.append(_windows(feats, yn, cal, p.cid, list(range(a - 1, n - H))))
    cat = lambda parts: (tuple(torch.cat([q[0][i] for q in parts]) for i in range(3)), torch.cat([q[1] for q in parts]))
    (Xtr, Ytr), (Xva, Yva) = cat(tr), cat(va)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CommodityCovariateLSTM(use_emb=use_emb, use_cal=use_cal)
    loss_fn = CostMatrixLoss(PRODUCTION_UNDERESTIMATE_PENALTY)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, best_ep, stale = float("inf"), None, -1, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Ytr), generator=gen)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(*[t[idx] for t in Xtr]), Ytr[idx]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = (model(*Xva) - Yva).abs().mean().item()  # normalised-space MAE (corridors differ in scale)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    [pooled] epoch {ep:02d} | val MAE (normalised) {v:.4f}")
        if v < best - 1e-6:
            best, best_ep, stale, best_state = v, ep, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= EARLY_STOP_PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"    [pooled] best checkpoint epoch {best_ep} (val MAE normalised {best:.4f})")
    return PooledForecaster(model, stats)


def lgb_feature_matrix(y: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Row t uses data up to and including t. Cols: y_t, y_t-6, y_t-13, roll7, roll30, dow(t+1), month(t+1)."""
    s = pd.Series(y)
    nxt = dates + pd.Timedelta(days=1)
    return np.column_stack([y, s.shift(6), s.shift(13), s.rolling(7).mean(), s.rolling(30).mean(),
                            np.asarray(nxt.dayofweek), np.asarray(nxt.month)]).astype(float)


SHIFT_TAU = PRODUCTION_UNDERESTIMATE_PENALTY / (PRODUCTION_UNDERESTIMATE_PENALTY + 1.0)


def _compute_quantile_shifts(
    F: np.ndarray,
    y: np.ndarray,
    seed: int,
    shift_window: int,
    shift_min_n: int,
    val_frac: float = 0.15,
    stride: int = 5,
    tau: float = SHIFT_TAU,
) -> np.ndarray:
    """Per-horizon rolling TAU-quantile residual shift fitted strictly before the backtest span."""
    n = len(y)
    cut = max(LGB_MIN_T + HORIZON + 5, int(n * (1.0 - val_frac)))
    origins = list(range(cut - 1, n - HORIZON, stride))
    shifts = np.zeros(HORIZON, dtype=np.float64)
    if len(origins) < shift_min_n:
        return shifts
    train_rows = np.arange(LGB_MIN_T, cut - HORIZON)
    if len(train_rows) < 10:
        return shifts
    origin_arr = np.asarray(origins, dtype=int)
    for h in range(HORIZON):
        valid_mask = origin_arr + 1 + h <= n - 1
        valid_origins = origin_arr[valid_mask]
        if len(valid_origins) < shift_min_n:
            continue
        m = lgb.LGBMRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            random_state=seed, verbose=-1, n_jobs=1,
        )
        m.fit(F[train_rows], y[train_rows + 1 + h])
        resid = y[valid_origins + 1 + h] - m.predict(F[valid_origins])
        shifts[h] = float(np.quantile(resid[-shift_window:], tau))
    return shifts


def forecast_lightgbm(
    p: CorridorPanel,
    seed: int = RANDOM_SEED,
    shift: str = "none",
    shift_window: int = 24,
    shift_min_n: int = 5,
) -> np.ndarray:
    """Direct multi-horizon LightGBM fit on all history; forecasts the next HORIZON days.
    Set shift='quantile' to add the optional rolling 2/3-quantile residual shift (Spec D-07)."""
    if shift not in ("none", "quantile"):
        raise ValueError("shift must be 'none' or 'quantile'")
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("lightgbm is required for model='lightgbm' / 'ensemble' (pip install lightgbm)")
    n = len(p.y)
    F = lgb_feature_matrix(p.y, p.dates)
    # features for the forecast origin t = n-1 (its 'next day' calendar columns refer to day n)
    out = np.empty(HORIZON)
    for h in range(HORIZON):
        rows = np.arange(LGB_MIN_T, n - 1 - h)  # targets y[t+1+h] <= y[n-1]
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=seed,
                              verbose=-1, n_jobs=1)
        m.fit(F[rows], p.y[rows + 1 + h])
        out[h] = m.predict(F[n - 1:n])[0]
    if shift == "quantile":
        out = out + _compute_quantile_shifts(F, p.y, seed, shift_window, shift_min_n)
    return out


MODEL_CHOICES = ("lstm", "lightgbm", "pooled_cal", "pooled_emb", "ensemble", "cold_start")
DEFAULT_MODEL = "ensemble"  # Ens: LGB + cal + q (user-promoted 24 Dec 2026; Option B gate remained NOT PASSED on cold start)
DEFAULT_SHIFT = "quantile"
COLD_START_MIN_DAYS = 90
_SNAIVE_K = np.arange(1, HORIZON + 1)
_SNAIVE_OFF = _SNAIVE_K - 7 * np.ceil(_SNAIVE_K / 7).astype(int)


def _seasonal_naive_at(y: np.ndarray, origin: int) -> np.ndarray:
    """Lag-7 seasonal naive forecast issued at `origin` (strictly uses indices <= origin)."""
    idx = np.clip(origin + _SNAIVE_OFF, 0, origin)
    return y[idx].astype(np.float64)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = SHIFT_TAU) -> torch.Tensor:
    err = target - pred
    return torch.maximum(tau * err, (tau - 1.0) * err).mean()


class RevINResidualLSTM(nn.Module):
    """Per-window RevIN-normalised LSTM predicting scaled delta over Seasonal Naive (lag=7)."""

    def __init__(self, n_past_feats: int = 6, n_cal: int = CAL_DIM, hidden: int = PRODUCTION_HIDDEN_SIZE,
                 horizon: int = HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(n_past_feats, hidden, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(hidden + n_cal + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        self.horizon = horizon
        self.register_buffer("hpos", torch.linspace(0.0, 1.0, horizon))

    def forward(self, x: torch.Tensor, cal: torch.Tensor) -> torch.Tensor:
        B, _, _ = x.shape
        H = self.horizon
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1][:, None, :].expand(B, H, -1)
        hp = self.hpos[None, :, None].expand(B, H, 1)
        return self.dec(torch.cat([h, cal, hp], dim=-1)).squeeze(-1)


def _revin_windows_for_panel(p: CorridorPanel, origins: List[int]):
    """Builds leak-free per-window RevIN tensors, future calendar, Seasonal Naive baselines, and scales."""
    cal_ext = calendar_covariates(
        p.dates.append(pd.date_range(p.dates[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D"))
    )
    dow = p.dates.dayofweek.to_numpy(dtype=np.float32) / 6.0
    m = p.dates.month.to_numpy(dtype=np.float32)
    msin = np.sin(2 * np.pi * m / 12.0)
    mc = np.cos(2 * np.pi * m / 12.0)
    n = len(p.y)

    xs, cs, sns, sds, ys = [], [], [], [], []
    for t in origins:
        win = p.y[t - PRODUCTION_LOOKBACK + 1:t + 1].astype(np.float32)
        mu = float(np.median(win))
        iqr = float(np.percentile(win, 75) - np.percentile(win, 25)) / 1.349
        sd = max(iqr, float(win.std()), 1e-3 * max(abs(mu), 1.0), 1e-6)
        wn = (win - mu) / sd
        l7 = np.concatenate([np.full(7, wn[0], dtype=np.float32), wn[:-7]])
        l14 = np.concatenate([np.full(14, wn[0], dtype=np.float32), wn[:-14]])
        sl = slice(t - PRODUCTION_LOOKBACK + 1, t + 1)
        xs.append(np.stack([wn, dow[sl], msin[sl], mc[sl], l7, l14], axis=1))
        cs.append(cal_ext[t + 1:t + 1 + HORIZON])
        sns.append(_seasonal_naive_at(p.y, t).astype(np.float32))
        sds.append(sd)
        ys.append(p.y[t + 1:t + 1 + HORIZON].astype(np.float32) if t + HORIZON < n else np.zeros(HORIZON, np.float32))

    return (
        torch.from_numpy(np.stack(xs).astype(np.float32)),
        torch.from_numpy(np.stack(cs).astype(np.float32)),
        torch.from_numpy(np.stack(sns).astype(np.float32)),
        torch.from_numpy(np.asarray(sds, dtype=np.float32)[:, None]),
        torch.from_numpy(np.stack(ys).astype(np.float32)),
    )


class RevINColdStartForecaster:
    """Zero-shot cold-start forecaster: RevIN + Seasonal-Naive residual + Pinball (tau=2/3)
    with causal online residual hedging against Seasonal Naive (lag=7)."""

    def __init__(self, model: RevINResidualLSTM):
        self.model = model

    def _predict_origins(self, p: CorridorPanel, origins: List[int]) -> tuple[np.ndarray, np.ndarray]:
        X, C, SN, SD, _ = _revin_windows_for_panel(p, origins)
        self.model.eval()
        with torch.no_grad():
            delta = self.model(X, C)
            pred = torch.clamp(SN + delta * SD, min=0.0).numpy().astype(np.float64)
        return pred, SN.numpy().astype(np.float64)

    def forecast(self, p: CorridorPanel, use_hedge: bool = True, eta: float = 4.0) -> np.ndarray:
        n = len(p.y)
        if n == 0:
            return np.zeros(HORIZON, dtype=np.float64)
        if n < PRODUCTION_LOOKBACK:
            return _seasonal_naive_at(p.y, n - 1)
        p_rev, p_sn = self._predict_origins(p, [n - 1])
        pred_rev, pred_sn = p_rev[0], p_sn[0]
        if not use_hedge or n < PRODUCTION_LOOKBACK + HORIZON + 2:
            return pred_rev
        # Causal online hedge weight from strictly realized historical origins (o + HORIZON <= n - 1)
        hist_origins = list(range(PRODUCTION_LOOKBACK - 1, n - HORIZON, 5))
        if len(hist_origins) < 2:
            return pred_rev
        h_rev, h_sn = self._predict_origins(p, hist_origins)
        act = np.stack([p.y[t + 1:t + 1 + HORIZON] for t in hist_origins])
        scale = max(float(np.median(np.abs(h_sn))), 1e-6)
        e_m, e_s = act - h_rev, act - h_sn
        l_m = float(np.maximum(SHIFT_TAU * e_m, (SHIFT_TAU - 1.0) * e_m).mean() / scale)
        l_s = float(np.maximum(SHIFT_TAU * e_s, (SHIFT_TAU - 1.0) * e_s).mean() / scale)
        m_min = min(l_m, l_s)
        wm, ws = math.exp(-eta * (l_m - m_min)), math.exp(-eta * (l_s - m_min))
        w = wm / (wm + ws)
        return np.maximum(0.0, w * pred_rev + (1.0 - w) * pred_sn)


def train_revin_cold_start(
    panel: Dict[tuple, CorridorPanel],
    train_keys: List[tuple],
    epochs: int = 15,
    patience: int = 4,
    batch_size: int = 128,
    val_frac: float = 0.15,
    seed: int = RANDOM_SEED,
    verbose: bool = False,
) -> RevINColdStartForecaster:
    """Trains RevIN + Seasonal-Naive residual LSTM with Pinball (tau=2/3) loss across established corridors."""
    L, H = PRODUCTION_LOOKBACK, HORIZON
    tr_parts, va_parts = [], []
    for k in train_keys:
        p = panel[k]
        n = len(p.y)
        a = int(n * (1.0 - val_frac))
        tr_o = list(range(L - 1, a - H))
        va_o = list(range(max(L - 1, a - 1), n - H))
        if tr_o and va_o:
            tr_parts.append(_revin_windows_for_panel(p, tr_o))
            va_parts.append(_revin_windows_for_panel(p, va_o))
    if not tr_parts or not va_parts:
        return RevINColdStartForecaster(RevINResidualLSTM())

    Xtr, Ctr, SNtr, SDtr, Ytr = (torch.cat([q[i] for q in tr_parts]) for i in range(5))
    Xva, Cva, SNva, SDva, Yva = (torch.cat([q[i] for q in va_parts]) for i in range(5))
    Rtr = torch.clamp((Ytr - SNtr) / SDtr, -8.0, 8.0)
    Rva = torch.clamp((Yva - SNva) / SDva, -8.0, 8.0)

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = RevINResidualLSTM(Xtr.shape[2], Ctr.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    best, best_state, stale = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Rtr), generator=gen)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = pinball_loss(model(Xtr[idx], Ctr[idx]), Rtr[idx], SHIFT_TAU)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = pinball_loss(model(Xva, Cva), Rva, SHIFT_TAU).item()
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"    [revin-cold] epoch {ep:02d} | val pinball {v:.4f}")
        if v < best - 1e-6:
            best, stale, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return RevINColdStartForecaster(model)


def _compute_ensemble_quantile_shifts(
    p: CorridorPanel,
    pooled: PooledForecaster,
    seed: int,
    shift_window: int,
    shift_min_n: int,
    val_frac: float = 0.15,
    stride: int = 5,
    tau: float = SHIFT_TAU,
) -> np.ndarray:
    """Per-horizon rolling TAU-quantile residual shift on the combined 50/50 ensemble forecast.
    Matches Study 5 'Ensemble: LightGBM + LSTM pooled+cal +quantile shift' using realized
    validation-span residuals only (no look-ahead)."""
    n = len(p.y)
    cut = max(LGB_MIN_T + HORIZON + 5, int(n * (1.0 - val_frac)))
    origins = list(range(cut - 1, n - HORIZON, stride))
    shifts = np.zeros(HORIZON, dtype=np.float64)
    if len(origins) < shift_min_n:
        return shifts
    train_rows = np.arange(LGB_MIN_T, cut - HORIZON)
    if len(train_rows) < 10:
        return shifts
    F = lgb_feature_matrix(p.y, p.dates)
    origin_arr = np.asarray(origins, dtype=int)
    p_pooled_val = pooled.forecast_at_origins(p, origins)
    for h in range(HORIZON):
        valid_mask = origin_arr + 1 + h <= n - 1
        valid_origins = origin_arr[valid_mask]
        if len(valid_origins) < shift_min_n:
            continue
        m = lgb.LGBMRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            random_state=seed, verbose=-1, n_jobs=1,
        )
        m.fit(F[train_rows], p.y[train_rows + 1 + h])
        p_ens = 0.5 * (m.predict(F[valid_origins]) + p_pooled_val[valid_mask, h])
        resid = p.y[valid_origins + 1 + h] - p_ens
        shifts[h] = float(np.quantile(resid[-shift_window:], tau))
    return shifts


def forecast_corridors(
    series_df: pd.DataFrame,
    corridors: list,
    model: str = DEFAULT_MODEL,
    epochs: int = MAX_EPOCHS,
    use_emb: bool = False,
    shift: str | None = None,
    shift_window: int = 24,
    shift_min_n: int = 5,
    seed: int = RANDOM_SEED,
    cold_start_days: int = COLD_START_MIN_DAYS,
) -> Dict[tuple, np.ndarray]:
    """{corridor_key: 14-day forecast (tonnes/day)} for the days AFTER the last observed date.
    When `shift` is None, defaults to DEFAULT_SHIFT ('quantile') for model='ensemble' and 'none' otherwise.
    Corridors with fewer than `cold_start_days` observations automatically route to the
    RevIN + Seasonal-Naive residual + Pinball + Hedge cold-start fallback (or Seasonal Naive if
    no established corridor exists)."""
    if model not in MODEL_CHOICES:
        raise ValueError(f"model must be one of {MODEL_CHOICES}")
    eff_shift = shift if shift is not None else (DEFAULT_SHIFT if model == "ensemble" else "none")
    if eff_shift not in ("none", "quantile"):
        raise ValueError("shift must be 'none' or 'quantile'")
    out: Dict[tuple, np.ndarray] = {}
    if model == "lstm":
        for origin, dest, commodity, _ in corridors:
            key = (origin, dest, commodity)
            print(f"\n▶ Training per-corridor LSTM for: {origin} -> {dest} [{commodity}]")
            net, dataset = train_corridor_model(series_df, key, epochs=epochs, seed=seed)
            if net is None:
                continue
            net.eval()
            with torch.no_grad():
                pred = net(torch.from_numpy(dataset.latest_window()[None].copy())).numpy().flatten()
            out[key] = dataset.denormalize(pred)
        return out

    panel = build_panel(series_df, corridors)
    established_keys = [k for k, p in panel.items() if len(p.y) >= cold_start_days]
    cold_keys = [k for k, p in panel.items() if len(p.y) < cold_start_days]
    established_panel = {k: panel[k] for k in established_keys}

    if model == "cold_start":
        if established_keys:
            revin = train_revin_cold_start(panel, established_keys, epochs=min(epochs, 15), seed=seed)
            for key, p in panel.items():
                out[key] = revin.forecast(p, use_hedge=True)
        else:
            for key, p in panel.items():
                out[key] = _seasonal_naive_at(p.y, len(p.y) - 1) if len(p.y) else np.zeros(HORIZON)
        return out

    pooled = None
    if established_panel and model in ("pooled_cal", "pooled_emb", "ensemble"):
        eff_emb = True if model == "pooled_emb" else (False if model == "pooled_cal" else use_emb)
        label = "commodity-embedding + calendar" if eff_emb else "calendar-only"
        print(f"\n▶ Training pooled {label} LSTM on {len(established_panel)} established corridor(s)")
        pooled = train_pooled_forecaster(established_panel, epochs=epochs, use_emb=eff_emb, seed=seed)

    for key in established_keys:
        p = panel[key]
        f_pooled = pooled.forecast(p) if pooled is not None else None
        f_lgb = (
            forecast_lightgbm(
                p,
                seed=seed,
                shift=eff_shift if model == "lightgbm" else "none",
                shift_window=shift_window,
                shift_min_n=shift_min_n,
            )
            if model in ("lightgbm", "ensemble")
            else None
        )
        if model == "ensemble":
            pred = 0.5 * (f_lgb + f_pooled)
            if eff_shift == "quantile":
                pred = pred + _compute_ensemble_quantile_shifts(
                    p, pooled, seed, shift_window, shift_min_n
                )
            out[key] = pred
        else:
            out[key] = {
                "lightgbm": f_lgb,
                "pooled_cal": f_pooled,
                "pooled_emb": f_pooled,
            }[model]

    if cold_keys:
        print(f"\n▶ Cold-start fallback (RevIN + SN-Res + Pinball + Hedge) for {len(cold_keys)} short-history corridor(s)")
        if established_keys:
            revin = train_revin_cold_start(panel, established_keys, epochs=min(epochs, 15), seed=seed)
            for key in cold_keys:
                out[key] = revin.forecast(panel[key], use_hedge=True)
        else:
            for key in cold_keys:
                py = panel[key].y
                out[key] = _seasonal_naive_at(py, len(py) - 1) if len(py) else np.zeros(HORIZON)
    return out


# ---------------------------------------------------------------------------
# Stage 6: Module 3 Compatible Cargo Struct Generation
# ---------------------------------------------------------------------------

def to_module3_cargo_format(corridor_key: tuple, forecast_tonnage: np.ndarray, start_date: pd.Timestamp) -> list:
    origin, dest, commodity = corridor_key
    cargos = []
    for i, tonnage in enumerate(forecast_tonnage):
        due_date = start_date + pd.Timedelta(days=i + 1)
        cargos.append({
            "id": f"{origin}_{dest}_{commodity}_{due_date.strftime('%Y%m%d')}",
            "origin": origin,
            "destination": dest,
            "commodity": commodity,
            "weight": round(float(max(0.0, tonnage)), 2),
            "priority": 0.8 if commodity in ["Coal", "Petroleum, Oil and Lubricant"] else 0.5,
            "due_date": due_date,
        })
    return cargos

def save_forecasted_cargos(cargos: list, filepath: str | Path | None = None):
    """Publish a complete JSON export atomically so concurrent readers see a full batch."""
    if not cargos:
        raise ValueError("Module 2 produced no forecasted cargos.")
    target = Path(filepath) if filepath is not None else forecast_store.FORECAST_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cargo in cargos:
        row = dict(cargo)
        if isinstance(row.get("due_date"), pd.Timestamp):
            row["due_date"] = row["due_date"].strftime("%Y-%m-%d")
        rows.append(row)

    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False)
    try:
        with temp:
            json.dump(rows, temp, indent=2, allow_nan=False)
        os.replace(temp.name, target)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    print(f"Exported {len(rows)} forecasted cargos to {target}")


def _prepare_series(
    n_corridors: int,
    seed: int = RANDOM_SEED,
    anchor_date: str | pd.Timestamp | None = DEFAULT_ANCHOR_DATE,
):
    annual_df, monthly_df, recent_df = load_annual_dataset(), load_monthly_dataset(), load_recent_dataset()
    growth_rates = fit_commodity_growth_rates(annual_df, recent_df)
    seasonal_index = fit_monthly_seasonal_index(monthly_df)
    corridors = fetch_chennai_corridors_from_graph(n_corridors=n_corridors, seed=seed)
    series_df = synthesize_corridor_series(
        corridors, growth_rates, seasonal_index, n_years=3, seed=seed, anchor_date=anchor_date
    )
    return corridors, series_df


def generate_module2_cargos(
    n_corridors: int = 8,
    epochs: int = MAX_EPOCHS,
    model: str = DEFAULT_MODEL,
    use_emb: bool = False,
    shift: str | None = None,
    seed: int = RANDOM_SEED,
    anchor_date: str | pd.Timestamp | None = DEFAULT_ANCHOR_DATE,
    cold_start_days: int = COLD_START_MIN_DAYS,
) -> list:
    """Programmatic entrypoint to run Module 2 and return forecasted cargos directly."""
    corridors, series_df = _prepare_series(n_corridors, seed=seed, anchor_date=anchor_date)
    last_date = series_df["date"].max()
    all_cargos = []
    for key, forecast in forecast_corridors(
        series_df, corridors, model, epochs, use_emb=use_emb, shift=shift, seed=seed,
        cold_start_days=cold_start_days,
    ).items():
        all_cargos.extend(to_module3_cargo_format(key, forecast, last_date))
    save_forecasted_cargos(all_cargos)
    return all_cargos


# ---------------------------------------------------------------------------
# Main Pipeline Entrypoint
# ---------------------------------------------------------------------------

def main(
    model: str = DEFAULT_MODEL,
    n_corridors: int = 8,
    epochs: int = MAX_EPOCHS,
    use_emb: bool = False,
    shift: str | None = None,
    seed: int = RANDOM_SEED,
    anchor_date: str | pd.Timestamp | None = DEFAULT_ANCHOR_DATE,
):
    print(f"Generating demand forecasts with {model} for up to {n_corridors} corridors.")
    cargos = generate_module2_cargos(
        n_corridors=n_corridors,
        epochs=epochs,
        model=model,
        use_emb=use_emb,
        shift=shift,
        seed=seed,
        anchor_date=anchor_date,
    )
    print(f"Emitted {len(cargos)} cargo allocations ready for Module 3.")
    print("Sample Cargo Payload for Optimization Solver:", cargos[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FreightOS Module 2 demand forecaster")
    ap.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL)
    ap.add_argument("--n-corridors", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--use-emb", action="store_true", help="enable commodity embedding for ensemble")
    ap.add_argument("--shift", choices=("none", "quantile"), default=None,
                    help="residual shift ('quantile' defaults on for ensemble, 'none' otherwise)")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--anchor-date", default=DEFAULT_ANCHOR_DATE, help="YYYY-MM-DD end date for synthetic history")
    a = ap.parse_args()
    main(
        model=a.model,
        n_corridors=a.n_corridors,
        epochs=a.epochs,
        use_emb=a.use_emb,
        shift=a.shift,
        seed=a.seed,
        anchor_date=a.anchor_date,
    )
