from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from xgboost import XGBRegressor

from preprocessing.pipeline import (
    RAW_NUMERIC_COLUMNS,
    LAG_COLUMNS,
    LAGS,
    ROLL_COLUMNS,
    ROLL_WINDOWS,
    VALID_RANGES,
    clean_raw_dataframe,
    fill_short_gaps,
    add_features,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "open_meteo_hcm.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

FORECAST_HORIZONS = [1, 2, 3, 4, 5]


def evaluate(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }


# Load và làm sạch dữ liệu
df = pd.read_csv(DATA_PATH)

print("Raw shape:", df.shape)

df = clean_raw_dataframe(df)
df = fill_short_gaps(df, max_gap_hours=2)


# Tạo target từ 1h đến 5h
for horizon in FORECAST_HORIZONS:
    df[f"target_aqi_{horizon}h"] = df["AQI"].shift(-horizon)


# Tạo feature
df = add_features(
    df,
    include_target=False
)


target_columns = [
    f"target_aqi_{h}h"
    for h in FORECAST_HORIZONS
]


feature_columns = [
    column
    for column in df.columns
    if column not in (
        ["time", "Wind_Dir"] + target_columns
    )
]


# Giữ cùng train/test period cho tất cả horizon
model_df = df.dropna(
    subset=feature_columns + target_columns
).copy()

print("Modeling shape:", model_df.shape)
print("Number of features:", len(feature_columns))


# Chia train/test theo thời gian
split = int(len(model_df) * 0.80)

train_df = model_df.iloc[:split].copy()
test_df = model_df.iloc[split:].copy()

X_train = train_df[feature_columns]
X_test = test_df[feature_columns]


print("\nTRAIN / TEST")

print(
    "Train:",
    train_df["time"].min(),
    "->",
    train_df["time"].max()
)

print(
    "Test:",
    test_df["time"].min(),
    "->",
    test_df["time"].max()
)


all_metrics = {}

prediction_df = pd.DataFrame({
    "time": test_df["time"].values,
    "current_aqi": test_df["AQI"].values,
})


# Train từng horizon
for horizon in FORECAST_HORIZONS:

    print(f"\nTraining AQI +{horizon}h")

    target_name = f"target_aqi_{horizon}h"

    y_train = train_df[target_name]
    y_test = test_df[target_name]


    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])

    ridge.fit(
        X_train,
        y_train
    )

    ridge_pred = ridge.predict(
        X_test
    )


    xgb = XGBRegressor(
        n_estimators=800,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.05,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    xgb.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    xgb_pred = xgb.predict(
        X_test
    )


    # Persistence baseline: AQI tương lai bằng AQI hiện tại
    naive_pred = test_df["AQI"].values


    ridge_metrics = evaluate(
        y_test,
        ridge_pred
    )

    xgb_metrics = evaluate(
        y_test,
        xgb_pred
    )

    naive_metrics = evaluate(
        y_test,
        naive_pred
    )


    all_metrics[f"{horizon}h"] = {
        "ridge": ridge_metrics,
        "xgboost": xgb_metrics,
        "naive": naive_metrics,
    }


    print("Ridge:")
    print(
        json.dumps(
            ridge_metrics,
            indent=2
        )
    )

    print("XGBoost:")
    print(
        json.dumps(
            xgb_metrics,
            indent=2
        )
    )

    print("Naive:")
    print(
        json.dumps(
            naive_metrics,
            indent=2
        )
    )


    joblib.dump(
        ridge,
        MODEL_DIR / f"ridge_aqi_{horizon}h.joblib"
    )

    joblib.dump(
        xgb,
        MODEL_DIR / f"xgboost_aqi_{horizon}h.joblib"
    )


    prediction_df[
        f"actual_aqi_{horizon}h"
    ] = y_test.values

    prediction_df[
        f"ridge_{horizon}h"
    ] = ridge_pred

    prediction_df[
        f"xgboost_{horizon}h"
    ] = xgb_pred

    prediction_df[
        f"naive_{horizon}h"
    ] = naive_pred

    prediction_df[
        f"xgboost_error_{horizon}h"
    ] = (
        y_test.values
        - xgb_pred
    )


all_metrics["data_split"] = {
    "train_start": str(
        train_df["time"].min()
    ),
    "train_end": str(
        train_df["time"].max()
    ),
    "test_start": str(
        test_df["time"].min()
    ),
    "test_end": str(
        test_df["time"].max()
    ),
}


config = {
    "feature_columns": feature_columns,
    "raw_numeric_columns": RAW_NUMERIC_COLUMNS,
    "lag_columns": LAG_COLUMNS,
    "lags": LAGS,
    "rolling_columns": ROLL_COLUMNS,
    "rolling_windows": ROLL_WINDOWS,
    "forecast_horizons_hours": FORECAST_HORIZONS,
    "minimum_history_hours": 25,
    "validation_ranges": VALID_RANGES,
}


(
    MODEL_DIR
    / "feature_config.json"
).write_text(
    json.dumps(
        config,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


(
    MODEL_DIR
    / "metrics.json"
).write_text(
    json.dumps(
        all_metrics,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


prediction_df.to_csv(
    RESULT_DIR / "predictions_1h_to_5h.csv",
    index=False
)


summary_rows = []


for horizon in FORECAST_HORIZONS:

    metrics = all_metrics[
        f"{horizon}h"
    ]

    summary_rows.append({
        "Horizon": f"+{horizon}h",
        "XGB_MAE": metrics["xgboost"]["MAE"],
        "XGB_RMSE": metrics["xgboost"]["RMSE"],
        "XGB_R2": metrics["xgboost"]["R2"],
        "Ridge_MAE": metrics["ridge"]["MAE"],
        "Naive_MAE": metrics["naive"]["MAE"],
    })


summary_df = pd.DataFrame(
    summary_rows
)


print("\nSUMMARY 1H -> 5H")

print(
    summary_df.to_string(
        index=False
    )
)


summary_df.to_csv(
    RESULT_DIR / "metrics_by_horizon.csv",
    index=False
)


plt.figure(figsize=(10, 6))

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["xgboost"]["MAE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="XGBoost MAE"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["ridge"]["MAE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Ridge MAE"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["naive"]["MAE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Naive MAE"
)

plt.title("MAE by Forecast Horizon")
plt.xlabel("Forecast Horizon (hours)")
plt.ylabel("MAE")
plt.xticks(FORECAST_HORIZONS)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "mae_by_horizon.png",
    dpi=150
)

plt.close()


plt.figure(figsize=(10, 6))

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["xgboost"]["RMSE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="XGBoost RMSE"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["ridge"]["RMSE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Ridge RMSE"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["naive"]["RMSE"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Naive RMSE"
)

plt.title("RMSE by Forecast Horizon")
plt.xlabel("Forecast Horizon (hours)")
plt.ylabel("RMSE")
plt.xticks(FORECAST_HORIZONS)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "rmse_by_horizon.png",
    dpi=150
)

plt.close()


plt.figure(figsize=(10, 6))

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["xgboost"]["R2"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="XGBoost R2"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["ridge"]["R2"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Ridge R2"
)

plt.plot(
    FORECAST_HORIZONS,
    [
        all_metrics[f"{h}h"]["naive"]["R2"]
        for h in FORECAST_HORIZONS
    ],
    marker="o",
    label="Naive R2"
)

plt.title("R2 by Forecast Horizon")
plt.xlabel("Forecast Horizon (hours)")
plt.ylabel("R2")
plt.xticks(FORECAST_HORIZONS)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "r2_by_horizon.png",
    dpi=150
)

plt.close()


plot_df = prediction_df.tail(300)

plt.figure(figsize=(14, 6))

plt.plot(
    plot_df["time"],
    plot_df["actual_aqi_5h"],
    label="Actual AQI +5h"
)

plt.plot(
    plot_df["time"],
    plot_df["xgboost_5h"],
    label="XGBoost +5h"
)

plt.plot(
    plot_df["time"],
    plot_df["ridge_5h"],
    label="Ridge +5h"
)

plt.title("Actual vs Predicted AQI +5h")
plt.xlabel("Time")
plt.ylabel("AQI")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "actual_vs_predicted_5h.png",
    dpi=150
)

plt.close()


print("\nCHECK TARGET SHIFT")

print(
    model_df[
        [
            "time",
            "AQI",
            "target_aqi_1h",
            "target_aqi_2h",
            "target_aqi_3h",
            "target_aqi_4h",
            "target_aqi_5h",
        ]
    ]
    .head(10)
    .to_string(index=False)
)


print("\n10 SAMPLE +5H PREDICTIONS")

print(
    prediction_df[
        [
            "time",
            "current_aqi",
            "actual_aqi_5h",
            "xgboost_5h",
            "ridge_5h",
        ]
    ]
    .tail(10)
    .to_string(index=False)
)


print("\nSaved:")
print("models/xgboost_aqi_1h.joblib -> 5h")
print("models/ridge_aqi_1h.joblib -> 5h")
print("results/predictions_1h_to_5h.csv")
print("results/metrics_by_horizon.csv")
print("results/mae_by_horizon.png")
print("results/rmse_by_horizon.png")
print("results/r2_by_horizon.png")
print("results/actual_vs_predicted_5h.png")