from fastapi import FastAPI, HTTPException, Query
import requests

from app.open_meteo_live import get_open_meteo_history
from app.predictor import forecast_from_history
from app.chat import ChatRequest, chat_with_rag

app = FastAPI(
    title="AQI Forecast API",
    version="2.0.0",
    description="Forecast AQI for the next 5 hours."
)


@app.get("/")
def home():
    return {
        "service": "AQI Forecast AI Service",
        "version": "2.0.0",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.get("/predict-live")
def predict_live(
    latitude: float = Query(
        default=10.8231
    ),
    longitude: float = Query(
        default=106.6297
    )
):

    try:

        history = get_open_meteo_history(
            latitude,
            longitude
        )

        records = history.to_dict(
            orient="records"
        )

        result = forecast_from_history(
            records
        )

        return {
            "location": {
                "latitude": latitude,
                "longitude": longitude
            },
            **result
        }

    except requests.exceptions.RequestException as exc:

        raise HTTPException(
            status_code=502,
            detail=f"Không gọi được Open-Meteo: {exc}"
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )
@app.post("/chat")
def chat(request: ChatRequest):

    try:
        return chat_with_rag(
            request.message
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )