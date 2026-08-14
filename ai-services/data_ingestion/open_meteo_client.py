from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from data_ingestion.config import (
    AIR_QUALITY_URL,
    AIR_QUALITY_VARIABLES,
    COLUMN_MAP,
    WEATHER_URL,
    WEATHER_VARIABLES,
    OpenMeteoConfig,
)


class OpenMeteoClient:
    """Small client dedicated only to external-data ingestion.

    It deliberately does NOT perform ML feature engineering. Its job is:
    Open-Meteo JSON -> tabular raw observations with a stable schema.
    """

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            payload = response.json()

        if payload.get("error"):
            raise RuntimeError(payload.get("reason", "Open-Meteo returned an error"))
        return payload

    def fetch_air_quality(self, cfg: OpenMeteoConfig) -> dict[str, Any]:
        params = {
            "latitude": cfg.latitude,
            "longitude": cfg.longitude,
            "timezone": cfg.timezone,
            "hourly": ",".join(AIR_QUALITY_VARIABLES),
            "past_days": cfg.past_days,
            "forecast_days": cfg.forecast_days,
        }
        return self._get_json(AIR_QUALITY_URL, params)

    def fetch_weather(self, cfg: OpenMeteoConfig) -> dict[str, Any]:
        params = {
            "latitude": cfg.latitude,
            "longitude": cfg.longitude,
            "timezone": cfg.timezone,
            "hourly": ",".join(WEATHER_VARIABLES),
            "past_days": cfg.past_days,
            "forecast_days": cfg.forecast_days,
        }
        return self._get_json(WEATHER_URL, params)

    @staticmethod
    def hourly_payload_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
        hourly = payload.get("hourly")
        if not hourly or "time" not in hourly:
            raise ValueError("Open-Meteo response does not contain hourly.time")

        df = pd.DataFrame(hourly)
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        return df

    def fetch_merged_frame(self, cfg: OpenMeteoConfig) -> tuple[pd.DataFrame, dict, dict]:
        air_json = self.fetch_air_quality(cfg)
        weather_json = self.fetch_weather(cfg)

        air = self.hourly_payload_to_frame(air_json)
        weather = self.hourly_payload_to_frame(weather_json)

        # Inner join guarantees each model row has matching air + weather timestamp.
        merged = air.merge(weather, on="time", how="inner")
        merged = merged.rename(columns=COLUMN_MAP)

        merged.insert(1, "latitude", cfg.latitude)
        merged.insert(2, "longitude", cfg.longitude)

        wanted = [
            "time",
            "latitude",
            "longitude",
            "PM10",
            "PM2.5",
            "CO",
            "NO2",
            "O3",
            "SO2",
            "AQI",
            "UV",
            "Temperature",
            "Humidity",
            "Rain",
            "Wind_Speed",
            "Wind_Dir",
        ]

        missing = [c for c in wanted if c not in merged.columns]
        if missing:
            raise ValueError(f"Missing expected Open-Meteo columns after merge: {missing}")

        merged = merged[wanted].sort_values("time").drop_duplicates("time", keep="last")
        return merged.reset_index(drop=True), air_json, weather_json
