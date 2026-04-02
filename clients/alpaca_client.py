"""
Alpaca API client for data fetching and trading.

Handles:
  - Historical bar data (SPY 15-min candles)
  - VIX data (via ^VIX or VIXY proxy)
  - Paper trading order execution
  - Account/position queries

Setup:
  1. Create free account at https://app.alpaca.markets/
  2. Generate API keys (Paper Trading)
  3. Add to .env file
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

from config.settings import ALPACA, MODEL

logger = logging.getLogger(__name__)


def _get_stock_client() -> object:
    from alpaca.data.historical import StockHistoricalDataClient

    if not ALPACA.is_configured:
        # Unauthenticated client — limited to free data (delayed, no options)
        return StockHistoricalDataClient()
    return StockHistoricalDataClient(ALPACA.api_key, ALPACA.secret_key)


def _get_trading_client() -> object:
    from alpaca.trading.client import TradingClient

    if not ALPACA.is_configured:
        raise RuntimeError(
            "Alpaca API keys not configured. "
            "Add ALPACA_API_KEY and ALPACA_SECRET_KEY to .env file. "
            "Get keys from https://app.alpaca.markets/"
        )
    return TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)


def fetch_bars(
    symbol: str = "SPY",
    start: str | None = None,
    end: str | None = None,
    timeframe: str = "15Min",
) -> pd.DataFrame:
    """
    Fetch historical bar data from Alpaca.

    Returns DataFrame with columns:
      timestamp, open, high, low, close, volume, vwap, trade_count
    """
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    client = _get_stock_client()

    # Parse timeframe
    tf_map = {
        "1Min": TimeFrame(1, TimeFrameUnit.Minute),
        "5Min": TimeFrame(5, TimeFrameUnit.Minute),
        "15Min": TimeFrame(15, TimeFrameUnit.Minute),
        "30Min": TimeFrame(30, TimeFrameUnit.Minute),
        "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
        "1Day": TimeFrame(1, TimeFrameUnit.Day),
    }
    tf = tf_map.get(timeframe, TimeFrame(15, TimeFrameUnit.Minute))

    start_dt = datetime.fromisoformat(start) if start else datetime.now() - timedelta(
        days=MODEL.lookback_days
    )
    end_dt = datetime.fromisoformat(end) if end else datetime.now()

    from alpaca.data.enums import DataFeed

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=tf,
        start=start_dt,
        end=end_dt,
        feed=DataFeed.IEX,  # Free plan uses IEX feed (not SIP)
    )

    bars = client.get_stock_bars(request)
    df = bars.df.reset_index()

    if "symbol" in df.columns:
        df = df[df["symbol"] == symbol].drop(columns=["symbol"])

    df = df.rename(columns={"timestamp": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    logger.info("Fetched %d %s bars for %s (%s to %s)", len(df), timeframe, symbol, start_dt.date(), end_dt.date())
    return df


def fetch_daily_bars(
    symbol: str = "SPY",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars."""
    return fetch_bars(symbol, start, end, timeframe="1Day")


def build_daily_features_from_bars(
    bars_15min: pd.DataFrame,
    vix_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Aggregate 15-min bars into daily trading features.

    For each trading day, computes:
      - open_10am: SPY price at 10:00 AM ET (entry time)
      - close_3pm: SPY price at 3:00 PM ET (exit time)
      - high, low: intraday high/low
      - first_30min_range: price range 9:30-10:00 AM
      - first_30min_direction: up or down in first 30 min
      - gap: overnight gap from prior close
      - volume_ratio: today's volume vs 20-day average
      - vix: VIX level for the day
    """
    df = bars_15min.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Convert to ET if timezone-aware
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert("America/New_York")
    df["date"] = df["datetime"].dt.date
    df["time"] = df["datetime"].dt.time

    daily_records = []
    dates = sorted(df["date"].unique())

    for i, date in enumerate(dates):
        day_data = df[df["date"] == date].sort_values("datetime")
        if len(day_data) < 4:  # Need at least a few bars
            continue

        # Find bars closest to key times
        from datetime import time as dt_time

        bars_before_10 = day_data[day_data["time"] <= dt_time(10, 0)]
        bars_at_3pm = day_data[day_data["time"] <= dt_time(15, 0)]
        bars_first_30 = day_data[day_data["time"] <= dt_time(10, 0)]

        if bars_before_10.empty or bars_at_3pm.empty:
            continue

        open_930 = day_data.iloc[0]["open"]
        open_10am = bars_before_10.iloc[-1]["close"]
        close_3pm = bars_at_3pm.iloc[-1]["close"]
        day_high = day_data["high"].max()
        day_low = day_data["low"].min()
        day_volume = day_data["volume"].sum()

        # After-entry high/low (for stop loss simulation)
        bars_after_10 = day_data[day_data["time"] > dt_time(10, 0)]
        high_after_entry = bars_after_10["high"].max() if not bars_after_10.empty else day_high
        low_after_entry = bars_after_10["low"].min() if not bars_after_10.empty else day_low

        # First 30 min range
        first_30_range = 0.0
        first_30_dir = 0
        if not bars_first_30.empty:
            first_30_high = bars_first_30["high"].max()
            first_30_low = bars_first_30["low"].min()
            first_30_range = (first_30_high - first_30_low) / open_930 if open_930 > 0 else 0
            first_30_close = bars_first_30.iloc[-1]["close"]
            first_30_dir = 1 if first_30_close > open_930 else -1

        # Overnight gap
        gap = 0.0
        if i > 0:
            prev_date = dates[i - 1]
            prev_data = df[df["date"] == prev_date].sort_values("datetime")
            if not prev_data.empty:
                prev_close = prev_data.iloc[-1]["close"]
                gap = (open_930 - prev_close) / prev_close if prev_close > 0 else 0

        record = {
            "date": date,
            "open_930": open_930,
            "open_10am": open_10am,
            "close_3pm": close_3pm,
            "high": day_high,
            "low": day_low,
            "high_after_entry": high_after_entry,
            "low_after_entry": low_after_entry,
            "volume": day_volume,
            "first_30min_range": first_30_range,
            "first_30min_direction": first_30_dir,
            "gap": gap,
        }

        # Hourly price snapshots for multi-hour entry evaluation
        record["price_10"] = open_10am
        for target_hour in [11, 12, 13, 14]:
            target_time = dt_time(target_hour, 0)
            bars_to_hour = day_data[day_data["time"] <= target_time]
            if not bars_to_hour.empty:
                record[f"price_{target_hour}"] = float(bars_to_hour.iloc[-1]["close"])
                # High/low after this hour's entry (for stop-loss simulation)
                bars_after_hour = day_data[day_data["time"] > target_time]
                record[f"high_after_{target_hour}"] = float(bars_after_hour["high"].max()) if not bars_after_hour.empty else close_3pm
                record[f"low_after_{target_hour}"] = float(bars_after_hour["low"].min()) if not bars_after_hour.empty else close_3pm
            else:
                record[f"price_{target_hour}"] = float("nan")
                record[f"high_after_{target_hour}"] = float("nan")
                record[f"low_after_{target_hour}"] = float("nan")

        daily_records.append(record)

    result = pd.DataFrame(daily_records)

    # Volume ratio (vs 20-day SMA)
    if not result.empty:
        result["volume_ratio"] = result["volume"] / result["volume"].rolling(20).mean()
        result["volume_ratio"] = result["volume_ratio"].fillna(1.0)

    # Merge VIX if provided
    if vix_daily is not None and not result.empty:
        vix_df = vix_daily.reset_index() if "datetime" not in vix_daily.columns else vix_daily.copy()
        # Alpaca returns datetime column; extract date and close
        if "datetime" in vix_df.columns:
            vix_df["date"] = pd.to_datetime(vix_df["datetime"]).dt.date
        elif "timestamp" in vix_df.columns:
            vix_df["date"] = pd.to_datetime(vix_df["timestamp"]).dt.date
        if "close" in vix_df.columns and "date" in vix_df.columns:
            vix_merged = vix_df[["date", "close"]].rename(columns={"close": "vix"})
            result = result.merge(vix_merged, on="date", how="left")
            result["vix"] = result["vix"].ffill().fillna(20.0)
            # VIXY is not VIX directly — scale it roughly (VIXY ~20 ≈ VIX ~20)
        else:
            result["vix"] = 20.0
    else:
        result["vix"] = 20.0  # Default VIX

    return result


def get_account_info() -> dict[str, str | float]:
    """Get paper trading account info."""
    client = _get_trading_client()
    account = client.get_account()
    return {
        "equity": float(account.equity),
        "cash": float(account.cash),
        "buying_power": float(account.buying_power),
        "portfolio_value": float(account.portfolio_value),
    }
