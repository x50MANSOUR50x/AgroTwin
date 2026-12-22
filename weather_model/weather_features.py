"""Shared data loading + feature building for Model 2 (Weather Prediction)."""
import glob, os
import numpy as np
import pandas as pd

RENAME = {
    "T2M": "temperature_c", "T2M_MAX": "temperature_max_c", "T2M_MIN": "temperature_min_c",
    "RH2M": "humidity_pct", "PRECTOTCORR": "rainfall_mm", "WS2M": "wind_speed_m_s",
    "ALLSKY_SFC_SW_DWN": "solar_radiation_mj_m2", "PS": "pressure_kpa",
}
BASE_VARS = list(RENAME.values())
REG_TARGETS = ["temperature_c", "temperature_max_c", "temperature_min_c", "humidity_pct", "wind_speed_m_s"]
RAIN_MM = 1.0          # a "rainy day" = at least 1 mm
MIN_HISTORY = 30       # days of history needed for the rolling features


def load_data(data_dir="data"):
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files in '{data_dir}'. Run download_data.py first.")
    df = pd.concat([pd.read_csv(f, parse_dates=["timestamp"]) for f in files], ignore_index=True)
    df = df.rename(columns=RENAME)
    df = df.replace(-999, np.nan)
    return df.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)


def _zone_features(g):
    g = g.sort_values("timestamp").reset_index(drop=True)
    cols = {"zone_id": g["zone_id"], "timestamp": g["timestamp"]}
    for v in BASE_VARS:
        s = g[v]
        for lag in range(0, 8):
            cols[f"{v}_lag{lag}"] = s.shift(lag)
        for w in (3, 7, 14, 30):
            cols[f"{v}_mean{w}"] = s.rolling(w).mean()
    cols["rain_sum7"] = g["rainfall_mm"].rolling(7).sum()
    cols["rain_sum30"] = g["rainfall_mm"].rolling(30).sum()
    cols["temp_change1"] = g["temperature_c"].diff()
    cols["humidity_change1"] = g["humidity_pct"].diff()
    cols["pressure_change1"] = g["pressure_kpa"].diff()
    cols["diurnal_range"] = g["temperature_max_c"] - g["temperature_min_c"]
    doy = g["timestamp"].dt.dayofyear
    cols["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    cols["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    cols["month"] = g["timestamp"].dt.month
    cols["latitude"] = g["latitude"]
    cols["longitude"] = g["longitude"]
    return pd.DataFrame(cols)


def build_features(df):
    """One row per (zone, day) using only that day and earlier days (no future information)."""
    return pd.concat([_zone_features(g) for _, g in df.groupby("zone_id")], ignore_index=True)


def feature_columns(feat):
    return [c for c in feat.columns if c not in ("zone_id", "timestamp")]


def build_targets(df, h):
    """Targets for horizon h (days ahead), aligned with build_features row order."""
    out = []
    for _, g in df.groupby("zone_id"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        t = pd.DataFrame({"zone_id": g["zone_id"], "timestamp": g["timestamp"]})
        for v in REG_TARGETS:
            t[f"y_{v}"] = g[v].shift(-h)
        t["y_rain_mm"] = g["rainfall_mm"].shift(-h)
        t["y_rain_day"] = (g["rainfall_mm"].shift(-h) >= RAIN_MM).astype(float).where(g["rainfall_mm"].shift(-h).notna())
        t["target_date"] = g["timestamp"] + pd.Timedelta(days=h)
        out.append(t)
    return pd.concat(out, ignore_index=True)
