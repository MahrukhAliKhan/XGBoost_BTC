# BTC/ETH 24h Direction Classifier

Predict whether the next 24h close will be up or down using an XGBoost classifier trained on 2 years of daily OHLCV data. The model is served via FastAPI.

## Approach (what & why)
- **Data**: 2 years of daily OHLCV from Binance API (default, most reliable), with fallbacks to Yahoo Finance (`yfinance`) and CoinGecko. Supports crypto tickers `BTC-USD` and `ETH-USD`. Daily bars align with the 24h target horizon.
- **Target**: `target = 1` if next-day close > today close, else `0`. Implemented with a forward price shift to avoid look-ahead.
- **Features (tech indicators)**: computed with `ta`:
  - RSI(14): captures momentum extremes.
  - MACD (12/26/9): trend + momentum crossover signals.
  - EMA10, EMA30: short/medium trend, their relative position helps regime detection.
  - Bollinger Bands (20, 2) with width: volatility and mean reversion context.
  - OBV: volume-confirmed momentum.
  - Daily return & range ratio: recent momentum and intraday volatility.
  - Raw OHLCV kept for baseline price/volume level context.
- **Validation**: chronological split (80/20 by default). Grid search uses `TimeSeriesSplit` to respect temporal order—prevents leakage from future into past.
- **Model**: `XGBClassifier` with grid over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree` (3+ tuned params). Chosen for handling nonlinear interactions and class imbalance robustness.
- **Evaluation**: precision/recall/F1 per class plus confusion matrix on the held-out last 20% of time. Discussion below on trading usability.

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
```

## Train the model
Downloads data, trains with time-series CV, saves artifacts.
```bash
# Default: uses Binance API (recommended, most reliable)
python train.py --ticker BTC-USD --period 2y --interval 1d --test-size 0.2

# Or explicitly specify source:
python train.py --ticker BTC-USD --period 2y --interval 1d --test-size 0.2 --source binance
python train.py --ticker BTC-USD --period 2y --interval 1d --test-size 0.2 --source yfinance
# Note: CoinGecko free API limited to 365 days max
python train.py --ticker BTC-USD --period 1y --interval 1d --test-size 0.2 --source coingecko
```
Artifacts (created in `artifacts/`):
- `xgb_model.joblib` — trained model
- `feature_columns.txt` — feature order for inference
- `metrics.json` — best params, classification report, confusion matrix

## Run the API
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive docs: http://127.0.0.1:8000/docs

### Example request (curl)
```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"ticker\": \"BTC-USD\", \"period\": \"180d\", \"interval\": \"1d\"}"
```
Response shape:
```json
{
  "ticker": "BTC-USD",
  "as_of": "2024-12-31T00:00:00",
  "prediction": 1,
  "prob_up": 0.54,
  "prob_down": 0.46,
  "threshold": 0.5,
  "feature_source_rows": 365
}
```

## Files
- `train.py` — entrypoint to fetch data, train, and save artifacts.
- `src/data.py` — data download + time-based split + labeling.
- `src/features.py` — technical indicators.
- `src/model_utils.py` — dataset prep, time-series grid search, evaluation, artifact saving.
- `api/main.py` — FastAPI app loading saved model for live predictions.
- `requirements.txt` — dependencies.

## Notes on trading usability
- Metrics are reported on a forward-looking holdout; expect modest F1 (crypto moves are noisy).
- Daily signals ignore fees/slippage and position sizing; production trading would require tighter risk controls, walk-forward retraining, and live latency checks.
- Class probabilities can inform position sizing rather than pure direction bets.

## Testing
- Basic: run `python train.py` then `uvicorn api.main:app --reload` and hit `/health` and `/predict`.
- Optional: add unit tests around feature generation and label alignment if extending.***

