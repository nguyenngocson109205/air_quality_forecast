# HCM AQI 3-Hour Forecast

Forecasts AQI **3 hours ahead** from hourly air-quality and weather observations.

## Models
- XGBoost Regressor
- Ridge Regression + StandardScaler

## Holdout results
- XGBoost: MAE 1.114, RMSE 1.846, R² 0.9933
- Ridge: MAE 2.399, RMSE 3.698, R² 0.9729

Chronological split:
- Train: 2023-01-02 00:00:00 → 2025-06-15 01:00:00
- Test: 2025-06-15 02:00:00 → 2026-01-24 20:00:00

## Shared preprocessing
Training and realtime inference call the same preprocessing functions:
- timestamp parsing + sorting
- numeric coercion
- duplicate removal
- plausible-range validation
- hourly reindexing
- short-gap interpolation only
- cyclic time features
- wind-direction sine/cosine
- lag features: 1h, 2h, 3h, 6h, 12h, 24h
- rolling mean/std: 3h, 6h, 12h, 24h for AQI, PM2.5, PM10
- rejection when recent history is insufficient

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

POST `/predict` with at least 25 consecutive hourly observations in `history`.
