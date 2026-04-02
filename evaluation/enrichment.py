"""
Shared data enrichment — adds alternative data signals to any daily DataFrame.

Used by both daily and intraday pipelines. All signals are shifted by 1 day
to avoid look-ahead bias.

Adds columns:
    btc_return, btc_5d — Bitcoin (global risk proxy)
    oil_return, oil_5d — Crude oil (inflation/geopolitical)
    gold_fut_return, gold_fut_5d — Gold futures (safe haven)
    usdjpy_return, usdjpy_5d — USD/JPY (carry trade risk)
    japan_return — Japan ETF (Asia session)
    china_return — China ETF (China risk)
    europe_return — Germany ETF (Europe session)
    move_level, move_change — MOVE index (bond volatility)
    yield_spread, spread_change — 30Y-5Y yield curve
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def enrich_with_alternative_data(df: pd.DataFrame, date_column: str = "date") -> pd.DataFrame:
    """
    Add alternative data signals to a DataFrame with a date column.
    All signals are shifted by 1 day (uses previous day's values).
    """
    import yfinance as yf

    dates = pd.to_datetime(df[date_column])
    df["_enrich_date"] = dates.dt.date if dates.dt.tz is None else dates.dt.tz_localize(None).dt.date

    # Overnight sentiment from 24/7 markets
    _OVERNIGHT = {
        "BTC-USD": "btc",
        "CL=F": "oil",
        "GC=F": "gold_fut",
        "USDJPY=X": "usdjpy",
    }
    for yf_sym, prefix in _OVERNIGHT.items():
        try:
            raw = yf.download(yf_sym, start="2010-01-01", interval="1d", progress=False)
            if raw is None or raw.empty:
                raise ValueError(f"No data for {yf_sym}")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.reset_index()
            raw["_date"] = raw["Date"].dt.date
            raw[f"{prefix}_return"] = raw["Close"].pct_change().shift(1)
            raw[f"{prefix}_5d"] = raw["Close"].pct_change(5).shift(1)
            merge_cols = ["_date", f"{prefix}_return", f"{prefix}_5d"]
            df = df.merge(raw[merge_cols], left_on="_enrich_date", right_on="_date", how="left")
            df = df.drop(columns=["_date"], errors="ignore")
            df[f"{prefix}_return"] = df[f"{prefix}_return"].ffill().fillna(0)
            df[f"{prefix}_5d"] = df[f"{prefix}_5d"].ffill().fillna(0)
            logger.info("Enrichment: %s — %d bars", yf_sym, len(raw))
        except Exception as e:
            logger.warning("Enrichment: %s failed: %s", yf_sym, e)
            df[f"{prefix}_return"] = 0.0
            df[f"{prefix}_5d"] = 0.0

    # Global markets (previous day close)
    _GLOBAL = {
        "EWJ": "japan",
        "FXI": "china",
        "EWG": "europe",
    }
    for yf_sym, prefix in _GLOBAL.items():
        try:
            raw = yf.download(yf_sym, start="2010-01-01", interval="1d", progress=False)
            if raw is None or raw.empty:
                raise ValueError(f"No data for {yf_sym}")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.reset_index()
            raw["_date"] = raw["Date"].dt.date
            raw[f"{prefix}_return"] = raw["Close"].pct_change().shift(1)
            df = df.merge(raw[["_date", f"{prefix}_return"]], left_on="_enrich_date", right_on="_date", how="left")
            df = df.drop(columns=["_date"], errors="ignore")
            df[f"{prefix}_return"] = df[f"{prefix}_return"].ffill().fillna(0)
            logger.info("Enrichment: %s — %d bars", yf_sym, len(raw))
        except Exception as e:
            logger.warning("Enrichment: %s failed: %s", yf_sym, e)
            df[f"{prefix}_return"] = 0.0

    # MOVE index (bond volatility)
    try:
        move = yf.download("^MOVE", start="2010-01-01", interval="1d", progress=False)
        if move is None or move.empty:
            raise ValueError("No MOVE data")
        if isinstance(move.columns, pd.MultiIndex):
            move.columns = move.columns.get_level_values(0)
        move = move.reset_index()
        move["_date"] = move["Date"].dt.date
        move["move_level"] = move["Close"].shift(1)
        move["move_change"] = move["Close"].pct_change().shift(1)
        df = df.merge(move[["_date", "move_level", "move_change"]], left_on="_enrich_date", right_on="_date", how="left")
        df = df.drop(columns=["_date"], errors="ignore")
        df["move_level"] = df["move_level"].ffill().fillna(100.0)
        df["move_change"] = df["move_change"].ffill().fillna(0)
        logger.info("Enrichment: MOVE — %d bars", len(move))
    except Exception as e:
        logger.warning("Enrichment: MOVE failed: %s", e)
        df["move_level"] = 100.0
        df["move_change"] = 0.0

    # Yield curve: 30Y - 5Y spread
    try:
        tyx = yf.download("^TYX", start="2010-01-01", interval="1d", progress=False)
        fvx = yf.download("^FVX", start="2010-01-01", interval="1d", progress=False)
        if tyx is None or tyx.empty or fvx is None or fvx.empty:
            raise ValueError("No yield data")
        if isinstance(tyx.columns, pd.MultiIndex):
            tyx.columns = tyx.columns.get_level_values(0)
        if isinstance(fvx.columns, pd.MultiIndex):
            fvx.columns = fvx.columns.get_level_values(0)
        tyx = tyx.reset_index()
        fvx = fvx.reset_index()
        tyx["_date"] = tyx["Date"].dt.date
        fvx["_date"] = fvx["Date"].dt.date
        curve = tyx[["_date", "Close"]].merge(fvx[["_date", "Close"]], on="_date", suffixes=("_30y", "_5y"))
        curve["yield_spread"] = (curve["Close_30y"] - curve["Close_5y"]).shift(1)
        curve["spread_change"] = curve["yield_spread"].diff()
        df = df.merge(curve[["_date", "yield_spread", "spread_change"]], left_on="_enrich_date", right_on="_date", how="left")
        df = df.drop(columns=["_date"], errors="ignore")
        df["yield_spread"] = df["yield_spread"].ffill().fillna(0)
        df["spread_change"] = df["spread_change"].ffill().fillna(0)
        logger.info("Enrichment: yield curve — %d bars", len(curve))
    except Exception as e:
        logger.warning("Enrichment: yield curve failed: %s", e)
        df["yield_spread"] = 0.0
        df["spread_change"] = 0.0

    df = df.drop(columns=["_enrich_date"], errors="ignore")
    return df
