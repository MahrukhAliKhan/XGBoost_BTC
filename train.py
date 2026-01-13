from __future__ import annotations

import argparse
import json
from pprint import pprint

from src.config import settings
from src.data import fetch_ohlcv
from src.model_utils import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost model for BTC/ETH moves.")
    parser.add_argument("--ticker", type=str, default=settings.ticker, help="Ticker symbol")
    parser.add_argument("--period", type=str, default=settings.period, help="Data lookback period")
    parser.add_argument("--interval", type=str, default=settings.interval, help="Data interval")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction for test split")
    parser.add_argument(
        "--source",
        type=str,
        default="binance",
        choices=["yfinance", "coingecko", "binance"],
        help="Data source preference (binance recommended for reliability)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Downloading {args.period} of {args.ticker} at {args.interval} interval...")
    df = fetch_ohlcv(
        args.ticker,
        period=args.period,
        interval=args.interval,
        prefer_source=args.source,
    )
    print(f"Fetched {len(df)} rows.")

    results = train_model(
        df,
        horizon=settings.target_horizon,
        min_history=settings.min_history,
        test_size=args.test_size,
    )
    print("Best params:")
    pprint(results["metrics"]["grid_best_params"])

    print("\nClassification report (test):")
    print(json.dumps(results["metrics"]["classification_report"], indent=2))

    print("\nConfusion matrix [[tn, fp], [fn, tp]]:")
    pprint(results["metrics"]["confusion_matrix"])

    print(f"\nModel saved to {settings.model_path}")
    print(f"Feature columns saved to {settings.feature_path}")
    print(f"Metrics saved to {settings.metrics_path}")


if __name__ == "__main__":
    main()

