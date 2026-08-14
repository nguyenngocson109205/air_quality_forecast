from pathlib import Path
from datetime import timedelta
import json
import joblib
import pandas as pd

from preprocessing.pipeline import (
    clean_raw_dataframe,
    fill_short_gaps,
    add_features,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

FORECAST_HORIZONS = [1, 2, 3, 4, 5]


config = json.loads(
    (MODEL_DIR / "feature_config.json").read_text(
        encoding="utf-8"
    )
)

feature_columns = config["feature_columns"]


xgb_models = {
    horizon: joblib.load(
        MODEL_DIR / f"xgboost_aqi_{horizon}h.joblib"
    )
    for horizon in FORECAST_HORIZONS
}


def get_aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"


def forecast_from_history(records):

    df = pd.DataFrame(records)

    df = clean_raw_dataframe(df)
    df = fill_short_gaps(
        df,
        max_gap_hours=2
    )

    if len(df) < 25:
        raise ValueError(
            "Cần ít nhất 25 giờ dữ liệu liên tục để dự báo."
        )

    df = add_features(
        df,
        include_target=False
    )

    latest = df.iloc[-1:]

    missing_features = [
        col
        for col in feature_columns
        if col not in latest.columns
    ]

    if missing_features:
        raise ValueError(
            f"Thiếu feature: {missing_features}"
        )

    X_latest = latest[
        feature_columns
    ]

    if X_latest.isna().any().any():
        raise ValueError(
            "Dữ liệu hiện tại chưa đủ để tạo lag/rolling feature."
        )

    current_time = pd.to_datetime(
        latest["time"].iloc[0]
    )

    current_aqi = float(
        latest["AQI"].iloc[0]
    )

    forecasts = []

    for horizon in FORECAST_HORIZONS:

        model = xgb_models[horizon]

        prediction = float(
            model.predict(
                X_latest
            )[0]
        )

        forecast_time = (
            current_time
            + timedelta(hours=horizon)
        )

        forecasts.append({
            "hours_ahead": horizon,
            "time": forecast_time.isoformat(),
            "aqi": round(prediction, 2),
            "category": get_aqi_category(
                prediction
            ),
        })

    history_df = (
        df[
            [
                "time",
                "AQI"
            ]
        ]
        .tail(12)
        .copy()
    )

    history = []

    for _, row in history_df.iterrows():

        aqi = float(
            row["AQI"]
        )

        history.append({
            "time": pd.to_datetime(
                row["time"]
            ).isoformat(),
            "aqi": round(aqi, 2),
            "category": get_aqi_category(
                aqi
            ),
        })

    return {
        "history": history,

        "current": {
            "time": current_time.isoformat(),
            "aqi": round(current_aqi, 2),
            "category": get_aqi_category(
                current_aqi
            ),
        },

        "forecast": forecasts,

        "model": "xgboost"
    }