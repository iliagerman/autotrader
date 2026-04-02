"""
prepare.py — IMMUTABLE DATA PIPELINE FOR INTRADAY SYSTEM

╔══════════════════════════════════════════════════════════╗
║  DO NOT MODIFY THIS FILE.                               ║
║  The agent (train.py) CANNOT change how data is loaded  ║
║  or how performance is measured.                        ║
╚══════════════════════════════════════════════════════════╝

MULTI-ASSET INTRADAY SYSTEM:
  Fetches 1-hour bars for SPY + cross-market ETFs (TLT, GLD, XLK, XLF, QQQ, IWM, SMH, HYG, XLE)
  + UVXY (intraday VIX proxy) + ES futures + TNX yield + daily VIX/VIX3M.
  Uses walk-forward cross-validation (5 folds on ~10 years of data).
  Agent predicts SPY direction from current bar to end of day (3PM close).
  Multiple entry points per day, hold until close, trades SPXL/SPXS.
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd


CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"

# Target instrument: the asset we predict and trade
# Change to "QQQ" to predict QQQ and trade TQQQ/SQQQ
TARGET_SYMBOL = os.environ.get("INTRADAY_TARGET", "SPY")

CACHE_FILE = CACHE_DIR / f"intraday_{TARGET_SYMBOL.lower()}_multi_asset.pkl"

# Cross-market assets to fetch alongside the target
# When predicting QQQ, SPY becomes a cross-market signal (and vice versa)
_ALL_CROSS = ["SPY", "TLT", "GLD", "XLK", "XLF", "QQQ", "IWM", "SMH", "HYG", "XLE"]
CROSS_ASSETS = [s for s in _ALL_CROSS if s != TARGET_SYMBOL]

# Intraday VIX proxy (fetched separately with special handling)
VIX_PROXY = "UVXY"

# How far back to fetch hourly data from Alpaca (free tier supports 7+ years)
LOOKBACK_START = "2016-01-01"

# Walk-forward folds: 5 folds matching actual data availability (~2020-07 onwards)
# Each fold: ~1.5-2 years train, ~6 months validation
FOLDS = [
    ("2020-07-01", "2022-01-01", "2022-07-01"),
    ("2020-07-01", "2022-07-01", "2023-01-01"),
    ("2020-07-01", "2023-01-01", "2023-07-01"),
    ("2020-07-01", "2023-07-01", "2024-01-01"),
    ("2020-07-01", "2024-01-01", "2024-07-01"),
]
PRIMARY_TRAIN_END = "2024-07-01"
PRIMARY_VAL_END = "2026-04-01"

logger = logging.getLogger(__name__)


def load_all_data(force_refresh: bool = False) -> pd.DataFrame:
    """
    Load multi-asset 1-hour bar data.

    Returns DataFrame with columns:
        datetime, date, open, high, low, close, volume, vwap, trade_count,
        tlt_return_1h, gld_return_1h, xlk_return_1h, xlf_return_1h,
        qqq_return_1h, iwm_return_1h, smh_return_1h, hyg_return_1h, xle_return_1h,
        uvxy_close, uvxy_return_1h, uvxy_return_4h,
        es_overnight, es_premarket, es_return_1h,
        tnx_yield, tnx_change,
        vix, vix_term_structure, bar_return, target
    """
    bars = _load_or_build_bars(force_refresh)
    bars["datetime"] = pd.to_datetime(bars["datetime"])
    bars["date"] = bars["datetime"].dt.date

    # Target: return from current bar's close to end-of-day close (3PM bar)
    # This is "will TARGET_SYMBOL go up or down from NOW to end of day?"
    day_close = bars.groupby("date")["close"].transform("last")
    bars["bar_return"] = (day_close - bars["close"]) / bars["close"]
    bars["target"] = np.where(bars["bar_return"] > 0, 1, -1)

    # Store the actual day-end close BEFORE dropping the last bar
    # (so train.py can compute overnight_gap correctly using 3PM close, not 2PM)
    bars["day_end_close"] = day_close

    # Drop last bar of each day (bar_return = 0, no time left to trade)
    last_bar_mask = bars.groupby("date").cumcount(ascending=False) == 0
    bars = bars[~last_bar_mask].copy().reset_index(drop=True)

    logger.info("Intraday multi-asset data: %d bars", len(bars))
    return bars


def load_bar_data(force_refresh: bool = False):
    """Legacy API for backward compatibility."""
    all_data = load_all_data(force_refresh)
    all_data["date_dt"] = pd.to_datetime(all_data["date"])
    train = all_data[all_data["date_dt"] < PRIMARY_TRAIN_END].drop(columns=["date_dt"]).reset_index(drop=True)
    val = all_data[
        (all_data["date_dt"] >= PRIMARY_TRAIN_END) & (all_data["date_dt"] < PRIMARY_VAL_END)
    ].drop(columns=["date_dt"]).reset_index(drop=True)
    return train, val


def evaluate_cross_validated(
    train_predict_fn,
    all_data: pd.DataFrame,
    bankroll: float = 10000.0,
) -> dict:
    """Run walk-forward CV using shared evaluation module."""
    from evaluation.cv import run_cross_validation

    return run_cross_validation(
        train_predict_fn=train_predict_fn,
        evaluate_single_fn=_evaluate_single,
        all_data=all_data,
        folds=FOLDS,
        primary_train_end=PRIMARY_TRAIN_END,
        primary_val_end=PRIMARY_VAL_END,
        date_column="date",
        bankroll=bankroll,
    )


def evaluate(predictions, confidences, val_bars, bankroll=10000.0, **kwargs):
    """Legacy single-split evaluate."""
    return _evaluate_single(predictions, confidences, val_bars, bankroll)


STOP_LOSS_PCT = 0.015  # 1.5% of position = ~0.5% adverse stock move * 3x leverage


def _evaluate_single(predictions, confidences, val_bars, bankroll=10000.0):
    """Evaluate intraday predictions on a single period.

    Uses IRON_LAWS from config for position sizing, trade limits, and risk
    management — same constraints as the daily system.
    Includes stop loss and skips first bar of day (9AM opening auction).
    """
    from config.iron_laws import IRON_LAWS

    if len(predictions) != len(val_bars):
        min_len = min(len(predictions), len(val_bars))
        predictions = predictions[:min_len]
        confidences = confidences[:min_len]
        val_bars = val_bars.iloc[:min_len]

    # Determine hour for each bar (for skip-first-bar logic)
    bar_datetimes = pd.to_datetime(val_bars["datetime"])
    if bar_datetimes.dt.tz is not None:
        bar_hours = bar_datetimes.dt.tz_convert("America/New_York").dt.hour
    else:
        bar_hours = bar_datetimes.dt.hour

    trades = []
    equity = bankroll
    daily_pnl = {}
    daily_trade_count = {}

    for i in range(len(val_bars)):
        if confidences[i] < 0.05:
            continue

        # Skip 9AM bar — opening auction is too noisy
        if bar_hours.iloc[i] == 9:
            continue

        direction = predictions[i]
        actual_return = val_bars.iloc[i]["bar_return"]
        if pd.isna(actual_return):
            continue

        date = str(val_bars.iloc[i].get("date", ""))

        # Enforce max trades per day
        day_count = daily_trade_count.get(date, 0)
        if day_count >= IRON_LAWS.max_trades_per_day:
            continue

        # Enforce daily loss limit
        day_pnl = daily_pnl.get(date, 0)
        valid, _ = IRON_LAWS.validate_daily_loss(day_pnl, equity)
        if not valid:
            continue

        position = min(equity * IRON_LAWS.max_position_pct, IRON_LAWS.max_position_dollars)
        if position < 10:
            continue

        # Compute raw P&L (hold to close)
        raw_pnl = position * actual_return * 3.0 * direction

        # Stop loss: cap losses at STOP_LOSS_PCT of position
        max_loss = -position * STOP_LOSS_PCT
        pnl = max(raw_pnl, max_loss)

        spread_cost = position * 0.0005
        pnl -= spread_cost

        equity += pnl
        daily_trade_count[date] = day_count + 1

        trades.append({
            "bar_index": i, "date": date, "direction": direction,
            "confidence": confidences[i], "actual_return": actual_return,
            "pnl": pnl, "equity": equity,
            "stopped": raw_pnl < max_loss,
        })
        daily_pnl[date] = daily_pnl.get(date, 0) + pnl

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

    num_trades = len(trades_df)
    net_profit = equity - bankroll
    win_rate = float((trades_df["pnl"] > 0).mean()) if num_trades > 0 else 0

    daily_returns = pd.Series(list(daily_pnl.values()))
    sharpe = float(np.sqrt(252) * daily_returns.mean() / daily_returns.std()) if len(daily_returns) > 1 and daily_returns.std() > 0 else 0.0

    max_dd = 0.0
    if not trades_df.empty:
        peak = trades_df["equity"].cummax()
        drawdown = (trades_df["equity"] - peak) / peak
        max_dd = float(drawdown.min())

    return {
        "net_profit": net_profit, "sharpe_ratio": sharpe, "win_rate": win_rate,
        "num_trades": num_trades, "max_drawdown": max_dd,
        "trading_days": len(daily_pnl),
        "avg_profit_per_trade": net_profit / num_trades if num_trades > 0 else 0,
        "_trades_df": trades_df,
    }


def _load_or_build_bars(force_refresh=False):
    if not force_refresh and CACHE_FILE.exists():
        logger.info("Loading cached intraday data from %s", CACHE_FILE)
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    bars = _fetch_multi_asset_data()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(bars, f)
    logger.info("Cached %d bars to %s", len(bars), CACHE_FILE)
    return bars


def _fetch_multi_asset_data():
    """Fetch 1-hour bars for SPY + cross-market ETFs + VIX."""
    from clients.alpaca_client import fetch_bars

    logger.info("Fetching multi-asset 1-hour bars from Alpaca...")

    # Target instrument bars — fetch all available history
    spy = fetch_bars(symbol=TARGET_SYMBOL, start=LOOKBACK_START, timeframe="1Hour")
    spy["datetime"] = pd.to_datetime(spy["datetime"])
    if spy["datetime"].dt.tz is not None:
        spy["datetime"] = spy["datetime"].dt.tz_convert("America/New_York")
    spy["hour"] = spy["datetime"].dt.hour
    spy = spy[(spy["hour"] >= 9) & (spy["hour"] < 16)].drop(columns=["hour"]).reset_index(drop=True)

    # Cross-market ETFs — compute hourly returns
    for symbol in CROSS_ASSETS:
        try:
            etf = fetch_bars(symbol=symbol, start=LOOKBACK_START, timeframe="1Hour")
            etf["datetime"] = pd.to_datetime(etf["datetime"])
            if etf["datetime"].dt.tz is not None:
                etf["datetime"] = etf["datetime"].dt.tz_convert("America/New_York")
            etf[f"{symbol.lower()}_close"] = etf["close"]
            etf[f"{symbol.lower()}_return_1h"] = etf["close"].pct_change()
            etf = etf[["datetime", f"{symbol.lower()}_close", f"{symbol.lower()}_return_1h"]]
            # Round datetime to hour for merging
            spy["merge_key"] = spy["datetime"].dt.floor("h")
            etf["merge_key"] = etf["datetime"].dt.floor("h")
            spy = spy.merge(etf[["merge_key", f"{symbol.lower()}_return_1h"]], on="merge_key", how="left")
            spy = spy.drop(columns=["merge_key"])
        except Exception as e:
            logger.warning("Could not fetch %s: %s. Using zeros.", symbol, e)
            spy[f"{symbol.lower()}_return_1h"] = 0.0

    # UVXY — intraday VIX proxy (hourly bars)
    try:
        uvxy = fetch_bars(symbol=VIX_PROXY, start=LOOKBACK_START, timeframe="1Hour")
        uvxy["datetime"] = pd.to_datetime(uvxy["datetime"])
        if uvxy["datetime"].dt.tz is not None:
            uvxy["datetime"] = uvxy["datetime"].dt.tz_convert("America/New_York")
        uvxy["uvxy_close"] = uvxy["close"]
        uvxy["uvxy_return_1h"] = uvxy["close"].pct_change()
        # Rolling 4-hour UVXY change (half-day vol shift)
        uvxy["uvxy_return_4h"] = uvxy["close"].pct_change(4)
        uvxy = uvxy[["datetime", "uvxy_close", "uvxy_return_1h", "uvxy_return_4h"]]
        spy["merge_key"] = spy["datetime"].dt.floor("h")
        uvxy["merge_key"] = uvxy["datetime"].dt.floor("h")
        spy = spy.merge(
            uvxy[["merge_key", "uvxy_close", "uvxy_return_1h", "uvxy_return_4h"]],
            on="merge_key",
            how="left",
        )
        spy = spy.drop(columns=["merge_key"])
        # Forward-fill UVXY within each day
        spy["uvxy_close"] = spy["uvxy_close"].ffill()
        spy["uvxy_return_1h"] = spy["uvxy_return_1h"].fillna(0)
        spy["uvxy_return_4h"] = spy["uvxy_return_4h"].fillna(0)
        logger.info("Fetched UVXY intraday proxy: %d bars", len(uvxy))
    except Exception as e:
        logger.warning("Could not fetch UVXY: %s. Using zeros.", e)
        spy["uvxy_close"] = 0.0
        spy["uvxy_return_1h"] = 0.0
        spy["uvxy_return_4h"] = 0.0

    # VIX (daily, forward-fill to hourly)
    try:
        import yfinance as yf
        vix = yf.download("^VIX", start="2015-01-01", interval="1d", progress=False)
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        vix = vix.reset_index()
        vix["date"] = vix["Date"].dt.date
        vix_daily = vix[["date", "Close"]].rename(columns={"Close": "vix"})
        # Shift by 1 day to avoid look-ahead bias
        vix_daily["vix"] = vix_daily["vix"].shift(1)
        spy["date_tmp"] = spy["datetime"].dt.date
        spy = spy.merge(vix_daily, left_on="date_tmp", right_on="date", how="left", suffixes=("", "_vix"))
        spy = spy.drop(columns=["date_tmp", "date_vix"], errors="ignore")
        spy["vix"] = spy["vix"].ffill().fillna(20.0)
    except Exception as e:
        logger.warning("Could not fetch VIX: %s. Using default.", e)
        spy["vix"] = 20.0

    # VIX3M for term structure
    try:
        import yfinance as yf
        vix3m = yf.download("^VIX3M", start="2015-01-01", interval="1d", progress=False)
        if isinstance(vix3m.columns, pd.MultiIndex):
            vix3m.columns = vix3m.columns.get_level_values(0)
        vix3m = vix3m.reset_index()
        vix3m["date"] = vix3m["Date"].dt.date
        vix3m_daily = vix3m[["date", "Close"]].rename(columns={"Close": "vix3m"})
        vix3m_daily["vix3m"] = vix3m_daily["vix3m"].shift(1)
        spy["date_tmp"] = spy["datetime"].dt.date
        spy = spy.merge(vix3m_daily, left_on="date_tmp", right_on="date", how="left", suffixes=("", "_vix3m"))
        spy = spy.drop(columns=["date_tmp", "date_vix3m"], errors="ignore")
        spy["vix3m"] = spy["vix3m"].ffill().fillna(20.0)
    except Exception:
        spy["vix3m"] = spy.get("vix", 20.0)

    spy["vix_term_structure"] = spy["vix"] / spy["vix3m"].replace(0, 1)

    # ES futures (S&P 500 futures) — overnight session data
    # Provides pre-market move and overnight sentiment
    try:
        import yfinance as yf
        # yfinance limits 1h data to 730 days, fetch in chunks
        es_chunks = []
        from datetime import datetime, timedelta
        chunk_end = datetime.now()
        chunk_start = chunk_end - timedelta(days=700)
        earliest = datetime(2016, 1, 1)
        while chunk_start >= earliest:
            chunk = yf.download("ES=F", start=chunk_start, end=chunk_end, interval="1h", progress=False)
            if isinstance(chunk.columns, pd.MultiIndex):
                chunk.columns = chunk.columns.get_level_values(0)
            if not chunk.empty:
                es_chunks.append(chunk)
            chunk_end = chunk_start
            chunk_start = chunk_end - timedelta(days=700)
        # Last chunk from earliest
        chunk = yf.download("ES=F", start=earliest, end=chunk_end, interval="1h", progress=False)
        if isinstance(chunk.columns, pd.MultiIndex):
            chunk.columns = chunk.columns.get_level_values(0)
        if not chunk.empty:
            es_chunks.append(chunk)

        if es_chunks:
            es = pd.concat(es_chunks).sort_index().drop_duplicates()
            es = es.reset_index()
            es["datetime"] = pd.to_datetime(es["Datetime" if "Datetime" in es.columns else "index"])
            if es["datetime"].dt.tz is not None:
                es["datetime"] = es["datetime"].dt.tz_convert("America/New_York")
            es["es_close"] = es["Close"]
            es["es_return_1h"] = es["Close"].pct_change()

            # Overnight return: ES change from previous day 4PM to today 9AM
            es["hour"] = es["datetime"].dt.hour
            es["date"] = es["datetime"].dt.date
            # Last ES bar of regular session (around 16:00) and first of next day
            eod = es[es["hour"] == 16].groupby("date")["es_close"].last()
            morning = es[es["hour"] == 9].groupby("date")["es_close"].first()
            es_overnight = (morning - eod.shift(1)) / eod.shift(1)
            es_overnight_map = dict(zip(es_overnight.index, es_overnight.values))

            # Pre-market momentum: ES return from midnight to 9AM
            midnight = es[es["hour"] == 0].groupby("date")["es_close"].first()
            premarket_move = (morning - midnight) / midnight.replace(0, np.nan)
            premarket_map = dict(zip(premarket_move.index, premarket_move.values))

            spy["date_tmp"] = spy["datetime"].dt.date
            spy["es_overnight"] = spy["date_tmp"].map(es_overnight_map).fillna(0)
            spy["es_premarket"] = spy["date_tmp"].map(premarket_map).fillna(0)

            # Also merge hourly ES return during market hours
            es_market = es[(es["hour"] >= 9) & (es["hour"] < 16)]
            spy["merge_key"] = spy["datetime"].dt.floor("h")
            es_market = es_market.copy()
            es_market["merge_key"] = es_market["datetime"].dt.floor("h")
            spy = spy.merge(
                es_market[["merge_key", "es_return_1h"]],
                on="merge_key", how="left",
            )
            spy = spy.drop(columns=["merge_key", "date_tmp"], errors="ignore")
            spy["es_return_1h"] = spy["es_return_1h"].fillna(0)
            logger.info("Fetched ES futures: %d hourly bars", len(es))
        else:
            raise ValueError("No ES data fetched")
    except Exception as e:
        logger.warning("Could not fetch ES futures: %s. Using zeros.", e)
        spy["es_overnight"] = 0.0
        spy["es_premarket"] = 0.0
        spy["es_return_1h"] = 0.0

    # 10-Year Treasury Yield (^TNX) — rate moves drive equity rotation
    try:
        import yfinance as yf
        tnx = yf.download("^TNX", start="2015-01-01", interval="1d", progress=False)
        if isinstance(tnx.columns, pd.MultiIndex):
            tnx.columns = tnx.columns.get_level_values(0)
        tnx = tnx.reset_index()
        tnx["date"] = tnx["Date"].dt.date
        tnx_daily = tnx[["date", "Close"]].rename(columns={"Close": "tnx_yield"})
        # Shift by 1 day to avoid look-ahead
        tnx_daily["tnx_yield"] = tnx_daily["tnx_yield"].shift(1)
        # Also compute yield change
        tnx_daily["tnx_change"] = tnx_daily["tnx_yield"].diff()
        spy["date_tmp"] = spy["datetime"].dt.date
        spy = spy.merge(tnx_daily, left_on="date_tmp", right_on="date", how="left", suffixes=("", "_tnx"))
        spy = spy.drop(columns=["date_tmp", "date_tnx"], errors="ignore")
        spy["tnx_yield"] = spy["tnx_yield"].ffill().fillna(4.0)
        spy["tnx_change"] = spy["tnx_change"].ffill().fillna(0)
        logger.info("Fetched 10Y yield: %d daily bars", len(tnx))
    except Exception as e:
        logger.warning("Could not fetch TNX: %s. Using defaults.", e)
        spy["tnx_yield"] = 4.0
        spy["tnx_change"] = 0.0

    # ── Alternative data: shared enrichment (BTC, oil, gold, global markets, bonds) ──
    from evaluation.enrichment import enrich_with_alternative_data
    spy = enrich_with_alternative_data(spy, date_column="datetime")

    logger.info("Multi-asset data: %d bars with %d columns", len(spy), len(spy.columns))
    return spy.reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    data = load_all_data()
    print(f"Total: {len(data)} bars")
    print(f"Columns: {list(data.columns)}")
    print(f"Date range: {data['date'].iloc[0]} to {data['date'].iloc[-1]}")
    print(f"Bars per day: ~{len(data) / data['date'].nunique():.1f}")
    for col in data.columns:
        if "return" in col or col in ["vix", "vix3m", "vix_term_structure"]:
            print(f"  {col}: mean={data[col].mean():.4f}, nulls={data[col].isna().sum()}")
