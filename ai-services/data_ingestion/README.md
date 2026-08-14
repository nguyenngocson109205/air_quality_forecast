# Open-Meteo ingestion

This folder is intentionally separated from preprocessing and model training.

Flow:

```text
Open-Meteo Air Quality API ----\
                                +--> merge by time --> data/open_meteo/merged/open_meteo_hcm.csv
Open-Meteo Weather API --------/
```

The collector also stores untouched source JSON responses in `data/open_meteo/raw/` for debugging and reproducibility.

## Collect

From the project root:

```bash
python -m data_ingestion.collect_dataset
```

Custom location / history window:

```bash
python -m data_ingestion.collect_dataset \
  --latitude 10.8231 \
  --longitude 106.6297 \
  --past-days 7
```

By default future forecast rows are removed from the merged training dataset. Use `--keep-future` only when you explicitly want forecast rows for debugging or inference experiments.

## Output schema

```text
time, latitude, longitude,
PM10, PM2.5, CO, NO2, O3, SO2, AQI, UV,
Temperature, Humidity, Rain, Wind_Speed, Wind_Dir
```

No lag, rolling-window, scaling, imputation strategy, or target is created here. Those belong in `preprocessing/` so training and realtime inference can reuse exactly the same feature logic.
