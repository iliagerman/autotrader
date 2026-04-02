"""
prepare.py — IMMUTABLE DATA PIPELINE AND EVALUATION HARNESS

╔══════════════════════════════════════════════════════════╗
║  DO NOT MODIFY THIS FILE.                               ║
║  The agent (train.py) CANNOT change how data is loaded  ║
║  or how performance is measured.                        ║
╚══════════════════════════════════════════════════════════╝

WALK-FORWARD CROSS-VALIDATION:
  Instead of one train/val split, we use 5 rolling windows.
  Each fold trains on 2 years and validates on the next 6 months.
  The score is the AVERAGE across all folds.
  This prevents overfitting to a single validation period.

  Fold 1: Train 2015-2019, Val 2019-H2
  Fold 2: Train 2016-2020, Val 2020-H2
  Fold 3: Train 2017-2021, Val 2021-H2
  Fold 4: Train 2018-2022, Val 2022-H2
  Fold 5: Train 2019-2023, Val 2023-H2
  Final:  Train 2015-2024, Val 2024-2025 (primary)

Usage from train.py:
    from prepare import load_all_data, evaluate_cross_validated
    all_data = load_all_data()
    result = evaluate_cross_validated(train_and_predict_fn, all_data)
    print(f"score: {result['score']:.4f}")
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from config.settings import CACHE_DIR
from evaluation.backtester import run_backtest
from evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

CACHE_FILE = CACHE_DIR / "prepared_data.pkl"

# Walk-forward folds: (train_start, train_end, val_end)
FOLDS = [
    ("2015-01-01", "2019-07-01", "2020-01-01"),
    ("2016-01-01", "2020-07-01", "2021-01-01"),
    ("2017-01-01", "2021-07-01", "2022-01-01"),
    ("2018-01-01", "2022-07-01", "2023-01-01"),
    ("2019-01-01", "2023-07-01", "2024-01-01"),
]

# Primary validation (most recent, used for detailed reporting)
PRIMARY_TRAIN_END = "2024-07-01"
PRIMARY_VAL_END = "2025-07-01"


def load_all_data(force_refresh: bool = False) -> pd.DataFrame:
    """
    Load ALL raw daily data as a single DataFrame.
    The cross-validation function handles splitting.

    Returns DataFrame with columns:
        date, open_930, open_10am, close_3pm, high, low,
        high_after_entry, low_after_entry, volume,
        first_30min_range, first_30min_direction, gap,
        volume_ratio, vix, target, actual_return
    """
    daily = _load_or_build_daily_data(force_refresh)

    daily["target"] = np.where(daily["close_3pm"] > daily["open_10am"], 1, -1)
    daily["actual_return"] = (daily["close_3pm"] - daily["open_10am"]) / daily["open_10am"]
    daily["date"] = pd.to_datetime(daily["date"])

    logger.info("Data loaded: %d total days (%s to %s)",
                len(daily), daily["date"].min().date(), daily["date"].max().date())
    return daily


def load_raw_data(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Legacy API — returns primary train/val split for backward compatibility."""
    daily = load_all_data(force_refresh)
    train = daily[daily["date"] < PRIMARY_TRAIN_END].copy().reset_index(drop=True)
    val = daily[
        (daily["date"] >= PRIMARY_TRAIN_END) & (daily["date"] < PRIMARY_VAL_END)
    ].copy().reset_index(drop=True)
    return train, val


def evaluate(
    predictions: np.ndarray,
    confidences: np.ndarray,
    val_data: pd.DataFrame,
    bankroll: float = 10000.0,
    use_options: bool = True,
    n_trials: int = 1,
) -> dict:
    """Legacy single-split evaluate for backward compatibility."""
    return _evaluate_single(predictions, confidences, val_data, bankroll)


DAILY_POSITION_PCT = 0.15    # 15% of bankroll per trade (options can lose 100% of premium)
DAILY_POSITION_CAP = 3000.0  # Hard cap per trade
HOURLY_ENTRY_HOURS = [10, 11, 12, 13, 14]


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


def _evaluate_single(
    predictions: np.ndarray,
    confidences: np.ndarray,
    val_data: pd.DataFrame,
    bankroll: float = 10000.0,
) -> dict:
    """Evaluate predictions on a single validation period."""
    trades, daily_returns, equity_curve = run_backtest(
        daily_data=val_data,
        predictions=predictions,
        confidences=confidences,
        bankroll=bankroll,
        use_options=True,  # SPY options (calls/puts)
        position_pct=DAILY_POSITION_PCT,
        position_cap=DAILY_POSITION_CAP,
    )

    metrics = compute_all_metrics(
        trades=trades,
        daily_returns=daily_returns,
        equity_curve=equity_curve,
        predictions=predictions,
        actuals=val_data["actual_return"].values[:len(predictions)]
        if "actual_return" in val_data.columns else None,
    )

    metrics["avg_profit_per_trade"] = (
        metrics["net_profit"] / metrics["num_trades"]
        if metrics["num_trades"] > 0 else 0
    )
    metrics["_trades_df"] = trades
    return metrics


def evaluate_hourly_cross_validated(
    train_predict_fn,
    all_data: pd.DataFrame,
    bankroll: float = 10000.0,
) -> dict:
    """
    Walk-forward CV with hourly re-evaluation.

    Unlike the standard CV, this calls train_predict_fn(train, val, hour) at each
    hour for each day, entering on the first confident signal.

    Args:
        train_predict_fn: fn(train_df, val_df, hour) -> (predictions, confidences)
    """
    from evaluation.backtester import run_hourly_backtest
    from evaluation.cv import _compute_score

    dates = pd.to_datetime(all_data["date"])
    fold_results = []

    for i, (train_start, train_end, val_end) in enumerate(FOLDS):
        train = all_data[
            (dates >= train_start) & (dates < train_end)
        ].copy().reset_index(drop=True)
        val = all_data[
            (dates >= train_end) & (dates < val_end)
        ].copy().reset_index(drop=True)

        if len(train) < 100 or len(val) < 20:
            continue

        trades, daily_returns, equity_curve = run_hourly_backtest(
            daily_data=val,
            train_data=train,
            train_predict_fn=train_predict_fn,
            hours=HOURLY_ENTRY_HOURS,
            bankroll=bankroll,
            use_options=True,
            position_pct=DAILY_POSITION_PCT,
            position_cap=DAILY_POSITION_CAP,
        )

        metrics = compute_all_metrics(
            trades=trades,
            daily_returns=daily_returns,
            equity_curve=equity_curve,
        )
        metrics["fold"] = i + 1
        metrics["_trades_df"] = trades
        fold_results.append(metrics)

    # Primary fold
    primary_train = all_data[dates < PRIMARY_TRAIN_END].copy().reset_index(drop=True)
    primary_val = all_data[
        (dates >= PRIMARY_TRAIN_END) & (dates < PRIMARY_VAL_END)
    ].copy().reset_index(drop=True)

    primary = None
    if len(primary_train) > 0 and len(primary_val) > 0:
        trades, daily_returns, equity_curve = run_hourly_backtest(
            daily_data=primary_val,
            train_data=primary_train,
            train_predict_fn=train_predict_fn,
            hours=HOURLY_ENTRY_HOURS,
            bankroll=bankroll,
            use_options=True,
            position_pct=DAILY_POSITION_PCT,
            position_cap=DAILY_POSITION_CAP,
        )

        primary = compute_all_metrics(
            trades=trades,
            daily_returns=daily_returns,
            equity_curve=equity_curve,
        )
        primary["fold"] = "primary"
        primary["_trades_df"] = trades
        fold_results.append(primary)

    if not fold_results:
        return {"score": -999, "net_profit": 0, "num_trades": 0}

    cv_folds = [r for r in fold_results if r["fold"] != "primary"]
    if primary is None:
        primary = next((r for r in fold_results if r["fold"] == "primary"), None)

    return _compute_score(cv_folds, primary)


# ── Data loading (unchanged) ──

def _load_or_build_daily_data(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and CACHE_FILE.exists():
        logger.info("Loading cached data from %s", CACHE_FILE)
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    try:
        daily = _fetch_from_yfinance()
    except Exception as e:
        logger.warning("yfinance failed (%s), trying Alpaca...", e)
        from config.settings import ALPACA
        if ALPACA.is_configured:
            daily = _fetch_from_alpaca()
        else:
            daily = _generate_synthetic_data()

    # Enrich with alternative data (BTC, oil, gold, global markets, bonds)
    from evaluation.enrichment import enrich_with_alternative_data
    daily = enrich_with_alternative_data(daily, date_column="date")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(daily, f)
    logger.info("Cached %d days of data to %s", len(daily), CACHE_FILE)
    return daily


def _fetch_from_yfinance() -> pd.DataFrame:
    import yfinance as yf

    logger.info("Fetching SPY + VIX daily data from yfinance (2015-present)...")
    spy = yf.download("SPY", start="2015-01-01", interval="1d", progress=False)
    vix = yf.download("^VIX", start="2015-01-01", interval="1d", progress=False)

    if spy.empty:
        raise RuntimeError("yfinance returned no SPY data")

    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = vix.columns.get_level_values(0)

    spy = spy.reset_index()
    vix = vix.reset_index()

    records = []
    for i in range(1, len(spy)):
        row = spy.iloc[i]
        prev = spy.iloc[i - 1]
        date = row["Date"].date() if hasattr(row["Date"], "date") else row["Date"]

        open_price = float(row["Open"])
        close_price = float(row["Close"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        volume = int(row["Volume"])
        prev_close = float(prev["Close"])

        gap = (open_price - prev_close) / prev_close if prev_close > 0 else 0
        daily_range = (high_price - low_price) / open_price if open_price > 0 else 0
        first_30_range = daily_range * 0.3
        first_30_dir = 1 if gap > 0 else -1
        open_10am = open_price * (1 + gap * 0.1)
        high_after = max(open_10am, close_price, high_price)
        low_after = min(open_10am, close_price, low_price)

        vix_row = vix[vix["Date"].dt.date == date] if not vix.empty else pd.DataFrame()
        vix_val = float(vix_row["Close"].iloc[0]) if not vix_row.empty else 20.0

        records.append({
            "date": date, "open_930": open_price, "open_10am": open_10am,
            "close_3pm": close_price, "high": high_price, "low": low_price,
            "high_after_entry": high_after, "low_after_entry": low_after,
            "volume": volume, "first_30min_range": first_30_range,
            "first_30min_direction": first_30_dir, "gap": gap, "vix": vix_val,
        })

    df = pd.DataFrame(records)
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume_ratio"].fillna(1.0)

    # Fetch hourly bars for recent ~2 years (yfinance limit) to get intraday prices
    df["price_10"] = df["open_10am"]
    for h in [11, 12, 13, 14]:
        df[f"price_{h}"] = float("nan")
        df[f"high_after_{h}"] = float("nan")
        df[f"low_after_{h}"] = float("nan")

    try:
        hourly_start = (pd.Timestamp.now() - pd.Timedelta(days=700)).strftime("%Y-%m-%d")
        spy_1h = yf.download("SPY", start=hourly_start, interval="1h", progress=False)
        if not spy_1h.empty:
            if isinstance(spy_1h.columns, pd.MultiIndex):
                spy_1h.columns = spy_1h.columns.get_level_values(0)
            spy_1h = spy_1h.reset_index()
            dt_col = "Datetime" if "Datetime" in spy_1h.columns else "index"
            spy_1h["datetime"] = pd.to_datetime(spy_1h[dt_col])
            if spy_1h["datetime"].dt.tz is not None:
                spy_1h["datetime"] = spy_1h["datetime"].dt.tz_convert("America/New_York")
            spy_1h["date"] = spy_1h["datetime"].dt.date
            spy_1h["hour"] = spy_1h["datetime"].dt.hour

            for target_hour in [11, 12, 13, 14]:
                hour_bars = spy_1h[spy_1h["hour"] == target_hour][["date", "Close"]].copy()
                hour_bars = hour_bars.rename(columns={"Close": f"price_{target_hour}"})
                df = df.merge(hour_bars, on="date", how="left", suffixes=("_old", ""))
                if f"price_{target_hour}_old" in df.columns:
                    df[f"price_{target_hour}"] = df[f"price_{target_hour}"].fillna(df[f"price_{target_hour}_old"])
                    df = df.drop(columns=[f"price_{target_hour}_old"])

            # Compute high_after/low_after for each hour from hourly bars
            for target_hour in [11, 12, 13, 14]:
                after_bars = spy_1h[spy_1h["hour"] > target_hour].groupby("date").agg(
                    high_after=("High", "max"), low_after=("Low", "min")
                ).reset_index()
                after_bars = after_bars.rename(columns={
                    "high_after": f"high_after_{target_hour}_new",
                    "low_after": f"low_after_{target_hour}_new",
                })
                df = df.merge(after_bars, on="date", how="left")
                if f"high_after_{target_hour}_new" in df.columns:
                    df[f"high_after_{target_hour}"] = df[f"high_after_{target_hour}_new"].combine_first(df[f"high_after_{target_hour}"])
                    df[f"low_after_{target_hour}"] = df[f"low_after_{target_hour}_new"].combine_first(df[f"low_after_{target_hour}"])
                    df = df.drop(columns=[f"high_after_{target_hour}_new", f"low_after_{target_hour}_new"])

            hourly_days = spy_1h["date"].nunique()
            logger.info("Merged hourly prices for %d days (from %s)", hourly_days, hourly_start)
    except Exception as e:
        logger.warning("Could not fetch hourly data from yfinance: %s", e)

    logger.info("Fetched %d days from yfinance (%s to %s)",
                len(df), df["date"].iloc[0], df["date"].iloc[-1])
    return df


def _fetch_from_alpaca() -> pd.DataFrame:
    from clients.alpaca_client import build_daily_features_from_bars, fetch_bars
    from config.settings import MODEL
    bars = fetch_bars(symbol=MODEL.symbol, timeframe=MODEL.bar_timeframe)
    try:
        vix_bars = fetch_bars(symbol="VIXY", timeframe="1Day")
    except Exception:
        vix_bars = None
    return build_daily_features_from_bars(bars, vix_bars)


def _generate_synthetic_data(n_days: int = 756, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2021-07-01", periods=n_days)
    returns = rng.normal(0.10 / 252, 0.01, n_days)
    prices = 440 * np.cumprod(1 + returns)
    records = []
    for i in range(n_days):
        p = prices[i]
        gap = rng.normal(0, 0.003)
        o = p * (1 + gap) if i > 0 else p
        c = o * (1 + rng.normal(0, 0.008))
        h = max(o, c) * 1.002
        lo = min(o, c) * 0.998
        records.append({
            "date": dates[i].date(), "open_930": o, "open_10am": o, "close_3pm": c,
            "high": h, "low": lo, "high_after_entry": h, "low_after_entry": lo,
            "volume": int(rng.lognormal(18.5, 0.3)), "first_30min_range": abs(gap),
            "first_30min_direction": 1 if gap > 0 else -1, "gap": gap, "vix": 20.0,
        })
    df = pd.DataFrame(records)
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume_ratio"].fillna(1.0)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    data = load_all_data()
    print(f"\nTotal: {len(data)} days ({data['date'].min().date()} to {data['date'].max().date()})")
    for i, (ts, te, ve) in enumerate(FOLDS):
        t = data[(data["date"] >= ts) & (data["date"] < te)]
        v = data[(data["date"] >= te) & (data["date"] < ve)]
        print(f"Fold {i+1}: train={len(t)} days, val={len(v)} days")
    pt = data[data["date"] < PRIMARY_TRAIN_END]
    pv = data[(data["date"] >= PRIMARY_TRAIN_END) & (data["date"] < PRIMARY_VAL_END)]
    print(f"Primary: train={len(pt)} days, val={len(pv)} days")
