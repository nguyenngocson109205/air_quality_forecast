from datetime import datetime
from pydantic import BaseModel, Field

class Observation(BaseModel):
    time: datetime
    PM10: float | None = None
    PM2_5: float | None = Field(default=None, alias="PM2.5")
    CO: float | None = None
    NO2: float | None = None
    O3: float | None = None
    SO2: float | None = None
    AQI: float | None = None
    UV: float | None = None
    Temperature: float | None = None
    Humidity: float | None = None
    Rain: float | None = None
    Wind_Speed: float | None = None
    Wind_Dir: float | None = None

    model_config = {"populate_by_name": True}

class ForecastRequest(BaseModel):
    history: list[Observation]

class ForecastResponse(BaseModel):
    forecast_horizon_hours: int
    timestamp: datetime
    xgboost_aqi: float
    ridge_aqi: float
    recommended_model: str
    recommended_aqi: float
