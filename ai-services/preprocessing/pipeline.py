from __future__ import annotations
import numpy as np
import pandas as pd

RAW_NUMERIC_COLUMNS = [
    "PM10", "PM2.5", "CO", "NO2", "O3", "SO2", "AQI", "UV",
    "Temperature", "Humidity", "Rain", "Wind_Speed", "Wind_Dir"
]
LAG_COLUMNS = [
    "AQI", "PM2.5", "PM10", "CO", "NO2", "O3", "SO2",
    "Temperature", "Humidity", "Wind_Speed"
]
LAGS = [1, 2, 3, 6, 12, 24]
ROLL_COLUMNS = ["AQI", "PM2.5", "PM10"]
ROLL_WINDOWS = [3, 6, 12, 24]

VALID_RANGES = {
    "PM10": (0, 2000),
    "PM2.5": (0, 1500),
    "CO": (0, 10000),
    "NO2": (0, 1000),
    "O3": (0, 1000),
    "SO2": (0, 1000),
    "AQI": (0, 500),
    "UV": (0, 30),
    "Temperature": (-20, 60),
    "Humidity": (0, 100),
    "Rain": (0, 1000),
    "Wind_Speed": (0, 250),
    "Wind_Dir": (0, 360),
}

def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    required = ["time"] + RAW_NUMERIC_COLUMNS
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out["time"] = pd.to_datetime(out["time"], errors="coerce")
    for c in RAW_NUMERIC_COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["time"])
    out = out.sort_values("time")
    out = out.drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    for col, (lo, hi) in VALID_RANGES.items():
        out.loc[~out[col].between(lo, hi), col] = np.nan

    return out

def fill_short_gaps(df: pd.DataFrame, max_gap_hours: int = 2) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    full_index = pd.date_range(out["time"].min(), out["time"].max(), freq="h")
    out = out.set_index("time").reindex(full_index)
    out.index.name = "time"

    out[RAW_NUMERIC_COLUMNS] = out[RAW_NUMERIC_COLUMNS].interpolate(
        method="time",
        limit=max_gap_hours,
        limit_direction="both",
    )
    return out.reset_index()

def add_features(df: pd.DataFrame, include_target: bool = False) -> pd.DataFrame:
    out = df.copy()
    t = out["time"]

    out["hour_sin"] = np.sin(2 * np.pi * t.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * t.dt.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * t.dt.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * t.dt.dayofweek / 7)
    out["month_sin"] = np.sin(2 * np.pi * (t.dt.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (t.dt.month - 1) / 12)

    out["wind_dir_sin"] = np.sin(np.deg2rad(out["Wind_Dir"]))
    out["wind_dir_cos"] = np.cos(np.deg2rad(out["Wind_Dir"]))

    for col in LAG_COLUMNS:
        for lag in LAGS:
            out[f"{col}_lag_{lag}h"] = out[col].shift(lag)

    for col in ROLL_COLUMNS:
        for window in ROLL_WINDOWS:
            out[f"{col}_rollmean_{window}h"] = (
                out[col].rolling(window, min_periods=window).mean()
            )
            out[f"{col}_rollstd_{window}h"] = (
                out[col].rolling(window, min_periods=window).std()
            )

    if include_target:
        out["target_aqi_3h"] = out["AQI"].shift(-3)

    return out

def preprocess_history_for_inference(
    raw_history: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    clean = clean_raw_dataframe(raw_history)
    clean = fill_short_gaps(clean, max_gap_hours=2)

    # 24h lag requires current row + 24 previous hourly rows.
    if len(clean) < 25:
        raise ValueError(
            f"Need at least 25 consecutive hourly observations; received {len(clean)}."
        )

    featured = add_features(clean, include_target=False)
    latest = featured.iloc[[-1]]

    missing_features = [c for c in feature_columns if c not in latest.columns]
    if missing_features:
        raise ValueError(f"Feature engineering mismatch: {missing_features}")

    X = latest[feature_columns]

    if X.isna().any(axis=None):
        bad = X.columns[X.isna().any()].tolist()
        raise ValueError(
            "Insufficient or invalid recent history. "
            f"Cannot compute model features: {bad}"
        )

    return X
