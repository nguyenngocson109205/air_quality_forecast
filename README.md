# Air Quality Forecasting & Local RAG Assistant

An end-to-end AI system for monitoring air quality, forecasting AQI for the next 1–5 hours, and providing contextual health guidance through a local RAG-powered chatbot.

## What this project does

This project helps users:

- Monitor current air quality using real-time data from Open-Meteo.
- View recent AQI history and visualize air-quality trends.
- Forecast AQI for the next 1 to 5 hours using machine learning.
- Compare forecasting performance between XGBoost, Ridge Regression, and a naive persistence baseline.
- Receive health-related air-quality guidance based on summarized WHO recommendations.
- Ask natural-language questions about AQI, PM2.5, air pollution, and the forecasting system through a local RAG chatbot.
- Run the AI pipeline locally without depending on external LLM APIs.

The system combines time-series forecasting, real-time environmental data, REST APIs, vector search, retrieval-augmented generation, and local LLM inference in one application.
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



Metric

| Horizon | MAE | RMSE | R² |
|---|---:|---:|---:|
| +1h | 0.50 | 1.34 | 0.997 |
| +2h | 0.90 | 2.25 | 0.992 |
| +3h | 1.26 | 2.83 | 0.987 |
| +4h | 1.66 | 3.22 | 0.984 |
| +5h | 2.25 | 4.02 | 0.974 |
