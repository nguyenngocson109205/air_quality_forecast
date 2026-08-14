from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from data_ingestion.config import OpenMeteoConfig
from data_ingestion.open_meteo_client import OpenMeteoClient


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "open_meteo" / "raw"
MERGED_DIR = ROOT / "data" / "open_meteo" / "merged"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect recent Ho Chi Minh City air-quality + weather data from Open-Meteo."
    )
    parser.add_argument("--latitude", type=float, default=10.8231)
    parser.add_argument("--longitude", type=float, default=106.6297)
    parser.add_argument("--timezone", default="Asia/Ho_Chi_Minh")
    parser.add_argument("--past-days", type=int, default=7)
    parser.add_argument("--forecast-days", type=int, default=1)
    parser.add_argument(
        "--keep-future",
        action="store_true",
        help="Keep forecast timestamps too. Default keeps only observations up to current local hour.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = OpenMeteoConfig(
        latitude=args.latitude,
        longitude=args.longitude,
        timezone=args.timezone,
        past_days=args.past_days,
        forecast_days=args.forecast_days,
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    client = OpenMeteoClient()
    merged, air_json, weather_json = client.fetch_merged_frame(cfg)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (RAW_DIR / f"air_quality_{stamp}.json").write_text(
        json.dumps(air_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RAW_DIR / f"weather_{stamp}.json").write_text(
        json.dumps(weather_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.keep_future:
        # Dataset-building mode: do not let future forecasts leak into training rows.
        now_local = pd.Timestamp.now(tz=args.timezone).floor("h").tz_localize(None)
        merged = merged[merged["time"] <= now_local].copy()

    output = MERGED_DIR / "open_meteo_hcm.csv"

    # Append safely across repeated collections, then deduplicate by time/location.
    if output.exists():
        old = pd.read_csv(output, parse_dates=["time"])
        merged = pd.concat([old, merged], ignore_index=True)

    merged = (
        merged.sort_values(["time", "latitude", "longitude"])
        .drop_duplicates(["time", "latitude", "longitude"], keep="last")
        .reset_index(drop=True)
    )
    merged.to_csv(output, index=False)

    print(f"Saved merged dataset: {output}")
    print(f"Rows: {len(merged)}")
    if not merged.empty:
        print(f"Time range: {merged['time'].min()} -> {merged['time'].max()}")
    print("Columns:")
    print(list(merged.columns))


if __name__ == "__main__":
    main()
