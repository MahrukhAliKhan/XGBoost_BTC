from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import settings
from src.data import fetch_ohlcv
from src.features import compute_features
from src.model_utils import load_feature_columns, load_model, load_scaler

app = FastAPI(title="Crypto Move Predictor", version="1.0.0")

model = load_model()
scaler = load_scaler()
feature_cols = load_feature_columns()


class PredictRequest(BaseModel):
    ticker: str = settings.ticker
    period: str = "180d"
    interval: str = settings.interval
    source: str = "binance"  # Data source: binance, yfinance, or coingecko


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        df = fetch_ohlcv(
            req.ticker,
            period=req.period,
            interval=req.interval,
            prefer_source=req.source,
        )
        df_feat = compute_features(df)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if len(df_feat) == 0:
        raise HTTPException(status_code=400, detail="Not enough data to compute features.")

    latest_row = df_feat.iloc[-1]
    try:
        X = latest_row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
        # Scale features using the same scaler from training
        X_scaled = scaler.transform(X)
    except KeyError as exc:
        raise HTTPException(status_code=500, detail=f"Feature mismatch: {exc}") from exc

    proba_up = float(model.predict_proba(X_scaled)[0][1])
    prediction = int(proba_up >= 0.5)

    return {
        "ticker": req.ticker,
        "as_of": latest_row["date"].isoformat() if isinstance(latest_row["date"], datetime) else str(latest_row["date"]),
        "prediction": prediction,
        "prob_up": proba_up,
        "prob_down": 1 - proba_up,
        "threshold": 0.5,
        "feature_source_rows": len(df_feat),
    }

