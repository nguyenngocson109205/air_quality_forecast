# Air Quality Forecasting & Local RAG Assistant

An end-to-end AI system for real-time air quality monitoring,
multi-horizon AQI forecasting, and a local RAG-powered chatbot.

## Features

- Real-time air quality data from Open-Meteo
- AQI forecasting for the next 1–5 hours
- XGBoost and Ridge Regression comparison
- Time-series lag and rolling feature engineering
- FastAPI AI microservice
- Node.js / Express backend integration
- Local LLM inference with Ollama + Qwen
- Multilingual semantic embeddings
- FAISS vector search
- RAG chatbot using WHO air-quality knowledge
- Web dashboard and interactive forecasting chart

Architecture:

Frontend
   │
   ▼
Node.js / Express
   │
   ├───────────────┐
   │               │
   ▼               ▼
AQI Forecast      Chat
   │               │
   ▼               ▼
FastAPI        FastAPI
   │               │
Open-Meteo       Embedding
   │               │
XGBoost          FAISS
                   │
                 Context
                   │
                 Qwen3
                 Ollama

Metric

| Horizon | MAE | RMSE | R² |
|---|---:|---:|---:|
| +1h | 0.50 | 1.34 | 0.997 |
| +2h | 0.90 | 2.25 | 0.992 |
| +3h | 1.26 | 2.83 | 0.987 |
| +4h | 1.66 | 3.22 | 0.984 |
| +5h | 2.25 | 4.02 | 0.974 |