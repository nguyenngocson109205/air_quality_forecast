from dataclasses import dataclass


@dataclass(frozen=True)
class OpenMeteoConfig:
    # Default point: Ho Chi Minh City. Override from CLI when needed.
    latitude: float = 10.8231
    longitude: float = 106.6297
    timezone: str = "Asia/Ho_Chi_Minh"

    # Air Quality API exposes recently archived forecasts through past_days.
    # Keep this configurable because availability/limits can change.
    past_days: int = 7
    forecast_days: int = 1


AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

AIR_QUALITY_VARIABLES = [
    "pm10",
    "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "us_aqi",
    "uv_index",
]

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Canonical schema that will later be shared with preprocessing/training/inference.
COLUMN_MAP = {
    "pm10": "PM10",
    "pm2_5": "PM2.5",
    "carbon_monoxide": "CO",
    "nitrogen_dioxide": "NO2",
    "sulphur_dioxide": "SO2",
    "ozone": "O3",
    "us_aqi": "AQI",
    "uv_index": "UV",
    "temperature_2m": "Temperature",
    "relative_humidity_2m": "Humidity",
    "rain": "Rain",
    "wind_speed_10m": "Wind_Speed",
    "wind_direction_10m": "Wind_Dir",
}
