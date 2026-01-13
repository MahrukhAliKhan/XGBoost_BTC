from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests
import yfinance as yf


COINGECKO_IDS = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
}

BINANCE_SYMBOLS = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
}


def fetch_binance_ohlcv(
    ticker: str,
    interval: str = "1d",
    limit: int = 1000,
) -> pd.DataFrame:
    """Fetch OHLCV data from Binance public API (no rate limits for historical data)."""
    symbol = BINANCE_SYMBOLS.get(ticker.upper())
    if symbol is None:
        raise ValueError(f"No Binance mapping for ticker {ticker}")

    # Map interval to Binance format
    interval_map = {
        "1d": "1d",
        "1h": "1h",
        "4h": "4h",
        "1w": "1w",
    }
    binance_interval = interval_map.get(interval, "1d")

    # Binance API endpoint
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": binance_interval,
        "limit": limit,  # Max 1000 candles
    }

    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code != 200:
        raise ValueError(f"Binance error {resp.status_code}: {resp.text}")

    data = resp.json()
    if not data:
        raise ValueError("Binance returned no data")

    # Binance returns: [Open time, Open, High, Low, Close, Volume, ...]
    df = pd.DataFrame(
        data,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df = df.astype(
        {
            "open": float,
            "high": float,
            "low": float,
            "close": float,
            "volume": float,
        }
    )
    df = df.sort_values("date").reset_index(drop=True)
    return df


def fetch_coingecko_ohlcv(
    ticker: str,
    days: int = 365,  # CoinGecko free API limit is 365 days
    vs_currency: str = "usd",
) -> pd.DataFrame:
    """Fallback: fetch daily prices/volume from CoinGecko and approximate OHLCV."""
    # CoinGecko free API only allows up to 365 days
    days = min(days, 365)
    
    coin_id = COINGECKO_IDS.get(ticker.upper())
    if coin_id is None:
        raise ValueError(f"No CoinGecko mapping for ticker {ticker}")

    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days, "interval": "daily"}
    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code != 200:
        raise ValueError(f"CoinGecko error {resp.status_code}: {resp.text}")
    data = resp.json()

    prices = data.get("prices", [])
    volumes = data.get("total_volumes", [])
    if not prices:
        raise ValueError("CoinGecko returned no price data")

    rows = []
    for i, (ts, price) in enumerate(prices):
        date = pd.to_datetime(ts, unit="ms")
        vol = volumes[i][1] if i < len(volumes) else None
        # CoinGecko returns one price per day with interval=daily; use it as OHLC
        rows.append(
            {
                "date": date.normalize(),
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": vol,
            }
        )
    df = pd.DataFrame(rows)
    return df


def fetch_ohlcv(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    auto_adjust: bool = True,
    max_retries: int = 3,
    prefer_source: str = "binance",  # "yfinance", "coingecko", or "binance"
) -> pd.DataFrame:
    """Download OHLCV data for a given ticker with retry logic and multiple fallbacks."""
    df = pd.DataFrame()

    def _try_yfinance() -> pd.DataFrame:
        """Attempt yfinance with retries."""
        nonlocal df
        for attempt in range(max_retries):
            try:
                ticker_obj = yf.Ticker(ticker)
                df = ticker_obj.history(period=period, interval=interval, auto_adjust=auto_adjust)

                if df.empty:
                    df = yf.download(
                        ticker,
                        period=period,
                        interval=interval,
                        auto_adjust=auto_adjust,
                        progress=False,
                    )

                if not df.empty:
                    return df

            except Exception as e:  # noqa: BLE001
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"Attempt {attempt + 1} failed: {e}.")
        return df

    def _try_binance() -> pd.DataFrame:
        """Fetch from Binance (supports full historical data)."""
        nonlocal df
        try:
            # Calculate limit based on period
            # For 2y at 1d interval, we need ~730 candles, but Binance max is 1000
            limit = 1000
            if period.endswith("y") and period[:-1].replace(".", "", 1).isdigit():
                years = float(period[:-1])
                if interval == "1d":
                    limit = min(int(years * 365), 1000)
                elif interval == "1h":
                    limit = min(int(years * 365 * 24), 1000)
            
            df = fetch_binance_ohlcv(ticker, interval=interval, limit=limit)
            return df
        except Exception as e:  # noqa: BLE001
            print(f"Binance fetch failed: {e}")
            return pd.DataFrame()

    def _try_coingecko() -> pd.DataFrame:
        """Fetch from CoinGecko (limited to 365 days for free API)."""
        nonlocal df
        try:
            # CoinGecko free API only allows 365 days max
            days = 365
            if period.endswith("y") and period[:-1].replace(".", "", 1).isdigit():
                requested_days = int(float(period[:-1]) * 365)
                days = min(requested_days, 365)  # Cap at 365
                if requested_days > 365:
                    print(f"Warning: CoinGecko free API limited to 365 days, requesting {days} days instead of {requested_days}")
            
            df = fetch_coingecko_ohlcv(ticker, days=days)
            return df
        except Exception as e:  # noqa: BLE001
            print(f"CoinGecko fetch failed: {e}")
            return pd.DataFrame()

    # Decide order based on prefer_source
    source = prefer_source.lower()
    if source == "binance":
        df = _try_binance()
        if df.empty:
            print("Binance failed, trying yfinance...")
            df = _try_yfinance()
        if df.empty:
            print("yfinance failed, trying CoinGecko...")
            df = _try_coingecko()
    elif source == "coingecko":
        df = _try_coingecko()
        if df.empty:
            print("CoinGecko failed, trying Binance...")
            df = _try_binance()
        if df.empty:
            print("Binance failed, trying yfinance...")
            df = _try_yfinance()
    else:  # default: yfinance
        df = _try_yfinance()
        if df.empty:
            print("yfinance failed, trying Binance...")
            df = _try_binance()
        if df.empty:
            print("Binance failed, trying CoinGecko...")
            df = _try_coingecko()

    if df.empty:
        raise ValueError(
            f"No data returned for {ticker}. "
            f"All data sources (yfinance, Binance, CoinGecko) failed."
        )

    # Normalize column names (handle both methods)
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    # Handle index - Ticker.history() uses DatetimeIndex, download() uses Date column
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        # The index name might be 'Date' or unnamed
        if "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})
        else:
            df = df.rename(columns={df.columns[0]: "date"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})
    else:
        df = df.reset_index().rename(columns={df.columns[0]: "date"})

    df["date"] = pd.to_datetime(df["date"])
    return df


def train_test_split_time(
    df: pd.DataFrame, test_size: float = 0.2, date_col: str = "date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split preserving order."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    split_idx = int(len(df) * (1 - test_size))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def add_forward_return_label(
    df: pd.DataFrame, horizon: int = 1, price_col: str = "close"
) -> pd.DataFrame:
    """Label 1 if price increases after horizon, else 0."""
    df = df.copy()
    df["future_price"] = df[price_col].shift(-horizon)
    df["target"] = (df["future_price"] > df[price_col]).astype(int)
    df = df.dropna(subset=["future_price"])
    return df

