from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochasticOscillator, WilliamsRIndicator
from ta.trend import (
    ADXIndicator,
    CCIIndicator,
    EMAIndicator,
    MACD,
    SMAIndicator,
    IchimokuIndicator,
)
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add comprehensive technical indicators and engineered features."""
    data = df.copy()
    close = data["close"]
    high = data["high"]
    low = data["low"]
    open_price = data["open"]
    volume = data["volume"]

    # === MOMENTUM INDICATORS ===
    data["rsi_14"] = RSIIndicator(close=close, window=14).rsi()
    data["rsi_7"] = RSIIndicator(close=close, window=7).rsi()
    data["rsi_21"] = RSIIndicator(close=close, window=21).rsi()

    stoch = StochasticOscillator(high=high, low=low, close=close, window=14)
    data["stoch_k"] = stoch.stoch()
    data["stoch_d"] = stoch.stoch_signal()

    data["williams_r"] = WilliamsRIndicator(high=high, low=low, close=close, lbp=14).williams_r()

    # === TREND INDICATORS ===
    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    data["macd"] = macd.macd()
    data["macd_signal"] = macd.macd_signal()
    data["macd_diff"] = macd.macd_diff()
    data["macd_hist"] = macd.macd_diff()  # Histogram

    # Multiple EMAs
    data["ema_5"] = EMAIndicator(close=close, window=5).ema_indicator()
    data["ema_10"] = EMAIndicator(close=close, window=10).ema_indicator()
    data["ema_20"] = EMAIndicator(close=close, window=20).ema_indicator()
    data["ema_30"] = EMAIndicator(close=close, window=30).ema_indicator()
    data["ema_50"] = EMAIndicator(close=close, window=50).ema_indicator()
    data["ema_200"] = EMAIndicator(close=close, window=200).ema_indicator()

    # SMAs
    data["sma_10"] = SMAIndicator(close=close, window=10).sma_indicator()
    data["sma_20"] = SMAIndicator(close=close, window=20).sma_indicator()
    data["sma_50"] = SMAIndicator(close=close, window=50).sma_indicator()

    # EMA/SMA ratios (trend strength)
    data["ema_10_30_ratio"] = data["ema_10"] / data["ema_30"]
    data["ema_20_50_ratio"] = data["ema_20"] / data["ema_50"]
    data["close_ema_20_ratio"] = close / data["ema_20"]
    data["close_ema_50_ratio"] = close / data["ema_50"]
    data["close_sma_20_ratio"] = close / data["sma_20"]

    # ADX (trend strength)
    adx = ADXIndicator(high=high, low=low, close=close, window=14)
    data["adx"] = adx.adx()
    data["adx_pos"] = adx.adx_pos()
    data["adx_neg"] = adx.adx_neg()

    # CCI (commodity channel index)
    data["cci"] = CCIIndicator(high=high, low=low, close=close, window=20).cci()

    # Ichimoku Cloud
    ichimoku = IchimokuIndicator(high=high, low=low)
    data["ichimoku_a"] = ichimoku.ichimoku_a()
    data["ichimoku_b"] = ichimoku.ichimoku_b()
    data["ichimoku_base"] = ichimoku.ichimoku_base_line()
    data["ichimoku_conversion"] = ichimoku.ichimoku_conversion_line()

    # === VOLATILITY INDICATORS ===
    bb = BollingerBands(close=close, window=20, window_dev=2)
    data["bb_high"] = bb.bollinger_hband()
    data["bb_low"] = bb.bollinger_lband()
    data["bb_mid"] = bb.bollinger_mavg()
    data["bb_width"] = (data["bb_high"] - data["bb_low"]) / data["close"]
    data["bb_pband"] = (close - data["bb_low"]) / (data["bb_high"] - data["bb_low"])  # %B

    # ATR (Average True Range)
    atr = AverageTrueRange(high=high, low=low, close=close, window=14)
    data["atr"] = atr.average_true_range()
    data["atr_pct"] = data["atr"] / close  # Normalized ATR

    # === VOLUME INDICATORS ===
    obv = OnBalanceVolumeIndicator(close=close, volume=volume)
    data["obv"] = obv.on_balance_volume()
    data["obv_ema"] = data["obv"].ewm(span=20).mean()  # OBV EMA

    data["volume_sma_20"] = volume.rolling(window=20).mean()
    data["volume_ratio"] = volume / data["volume_sma_20"]  # Volume vs average

    # === PRICE FEATURES ===
    data["daily_return"] = close.pct_change()
    data["daily_return_abs"] = data["daily_return"].abs()
    data["range_ratio"] = (high - low) / close
    data["body_ratio"] = (close - open_price).abs() / close
    data["upper_shadow"] = (high - np.maximum(open_price, close)) / close
    data["lower_shadow"] = (np.minimum(open_price, close) - low) / close

    # === LAG FEATURES (past values) ===
    for lag in [1, 2, 3, 5, 7]:
        data[f"close_lag_{lag}"] = close.shift(lag)
        data[f"return_lag_{lag}"] = data["daily_return"].shift(lag)
        data[f"volume_lag_{lag}"] = volume.shift(lag)

    # === ROLLING STATISTICS ===
    for window in [5, 10, 20]:
        data[f"return_mean_{window}"] = data["daily_return"].rolling(window=window).mean()
        data[f"return_std_{window}"] = data["daily_return"].rolling(window=window).std()
        data[f"return_max_{window}"] = data["daily_return"].rolling(window=window).max()
        data[f"return_min_{window}"] = data["daily_return"].rolling(window=window).min()
        data[f"volatility_{window}"] = data["daily_return"].rolling(window=window).std() * np.sqrt(window)

    # === PRICE PATTERNS ===
    # Higher highs / Lower lows
    data["higher_high"] = (high > high.shift(1)).astype(int)
    data["lower_low"] = (low < low.shift(1)).astype(int)
    data["higher_high_5"] = (high > high.rolling(5).max().shift(1)).astype(int)
    data["lower_low_5"] = (low < low.rolling(5).min().shift(1)).astype(int)

    # Price position relative to recent range
    data["price_position_10"] = (close - low.rolling(10).min()) / (
        high.rolling(10).max() - low.rolling(10).min()
    )
    data["price_position_20"] = (close - low.rolling(20).min()) / (
        high.rolling(20).max() - low.rolling(20).min()
    )

    # === MOMENTUM FEATURES ===
    data["momentum_5"] = close / close.shift(5) - 1
    data["momentum_10"] = close / close.shift(10) - 1
    data["momentum_20"] = close / close.shift(20) - 1

    # Rate of change
    data["roc_5"] = ((close - close.shift(5)) / close.shift(5)) * 100
    data["roc_10"] = ((close - close.shift(10)) / close.shift(10)) * 100

    # === VOLUME-PRICE TRENDS ===
    data["vwap"] = (high + low + close).div(3).mul(volume).cumsum().div(volume.cumsum())
    data["price_vwap_ratio"] = close / data["vwap"]

    # === FEATURE INTERACTIONS ===
    data["rsi_volume_interaction"] = data["rsi_14"] * data["volume_ratio"]
    data["macd_volume_interaction"] = data["macd_diff"] * data["volume_ratio"]
    data["bb_rsi_interaction"] = data["bb_pband"] * data["rsi_14"]

    # === MARKET REGIME INDICATORS ===
    data["trend_strength"] = np.abs(data["adx"]) / 100
    data["volatility_regime"] = (data["atr_pct"] > data["atr_pct"].rolling(20).mean()).astype(int)
    data["volume_regime"] = (data["volume_ratio"] > 1.2).astype(int)

    # Drop rows with NaN (from rolling calculations and shifts)
    data = data.dropna().reset_index(drop=True)
    return data


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get all feature columns, excluding date and target."""
    exclude_cols = {"date", "target", "future_price"}
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Ensure we have some basic features
    required = ["close", "high", "low", "open", "volume"]
    missing = [col for col in required if col not in feature_cols]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")
    
    return sorted(feature_cols)  # Sort for consistency

