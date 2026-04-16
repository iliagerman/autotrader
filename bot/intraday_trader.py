"""
Live paper trading bot for QQQ intraday prediction.

Workflow:
  1. Every hour from 10AM-2PM ET, fetch data and predict
  2. If confident, buy TQQQ (bullish) or SQQQ (bearish)
  3. Close all positions at 3:00 PM ET
  4. Max 3 trades per day

Usage:
  python -m bot.intraday_trader              # Run once (today's session)
  python -m bot.intraday_trader --continuous # Run every trading day
  python -m bot.intraday_trader --test       # Test prediction
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from config.iron_laws import IRON_LAWS
from config.settings import ALPACA_INTRADAY, PROJECT_ROOT

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

TRADE_LOG = PROJECT_ROOT / "bot" / "intraday_trade_log.csv"
LOG_DIR = PROJECT_ROOT / "bot" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
DAILY_LOG_FILE = LOG_DIR / f"intraday_{_today_str}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(DAILY_LOG_FILE, mode="a"),
    ],
)
logger = logging.getLogger(__name__)

# Intraday-specific settings
TARGET_SYMBOL = "QQQ"
LONG_ETF = "TQQQ"
SHORT_ETF = "SQQQ"
TRADING_HOURS = [10, 11, 12, 13, 14]  # Skip 9AM (noisy opening)


def now_et() -> datetime:
    return datetime.now(ET)


def is_market_open() -> bool:
    """Check if market is open using Alpaca's clock + calendar (handles holidays)."""
    try:
        from alpaca.trading.requests import GetCalendarRequest
        client = _get_trading_client()
        clock = client.get_clock()
        if not clock.is_open:
            return False
        # Double-check: verify today is actually a trading day (catches holidays
        # where paper trading clock incorrectly reports open)
        today = now_et().date()
        calendar = client.get_calendar(GetCalendarRequest(start=today, end=today))
        if not calendar:
            logger.warning("No calendar entry for %s — likely a holiday. Skipping.", today)
            return False
        return True
    except Exception as e:
        logger.warning("Could not check market clock: %s. Falling back to time check.", e)
        t = now_et()
        if t.weekday() >= 5:
            return False
        return t.replace(hour=9, minute=30) <= t <= t.replace(hour=16, minute=0)


def wait_until(target_hour: int, target_minute: int) -> None:
    while True:
        t = now_et()
        target = t.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
        if t >= target:
            return
        wait_seconds = (target - t).total_seconds()
        if wait_seconds > 60:
            logger.info("Waiting until %02d:%02d ET (%.0f min)...", target_hour, target_minute, wait_seconds / 60)
            time.sleep(min(wait_seconds - 30, 300))
        else:
            time.sleep(max(wait_seconds, 1))


def _get_trading_client():
    from alpaca.trading.client import TradingClient
    return TradingClient(ALPACA_INTRADAY.api_key, ALPACA_INTRADAY.secret_key, paper=True)


def get_prediction() -> tuple[int, float, dict]:
    """
    Train model and predict current bar's direction to close.
    Uses the exact train_and_predict from intraday/train.py.
    """
    import os
    os.environ["INTRADAY_TARGET"] = TARGET_SYMBOL
    sys.path.insert(0, str(PROJECT_ROOT / "intraday"))
    from prepare import load_all_data

    # Always force refresh to get latest market data — cached pickle goes stale
    from train import compute_features, get_feature_columns

    logger.info("Loading %s data and training model...", TARGET_SYMBOL)
    all_data = load_all_data(force_refresh=True)

    # Compute features on the FULL dataset so rolling windows are valid for
    # the last row, then split into train/current for the model.
    all_featured = compute_features(all_data)
    feature_cols = [c for c in get_feature_columns() if c in all_featured.columns]
    all_clean = all_featured.dropna(subset=feature_cols)

    train_feat = all_clean.iloc[:-1].reset_index(drop=True)
    current_feat = all_clean.iloc[-1:].reset_index(drop=True)

    if len(train_feat) < 50 or len(current_feat) == 0:
        logger.warning("Insufficient data: train=%d, current=%d", len(train_feat), len(current_feat))
        return 0, 0.0, {"date": str(now_et().date()), "price": 0, "confidence": 0, "features": {}}

    tX = np.nan_to_num(train_feat[feature_cols].values.astype(np.float32))
    ty = ((train_feat["target"].values + 1) / 2).astype(int)
    vX = np.nan_to_num(current_feat[feature_cols].values.astype(np.float32))

    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=450, max_depth=3, num_leaves=8, min_child_samples=20,
        reg_alpha=2.0, reg_lambda=4.0, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.7, colsample_bynode=0.8,
        random_state=42, verbosity=-1,
    )
    model.fit(tX, ty)
    vp = model.predict_proba(vX)[:, 1]
    direction = int(1 if vp[0] > 0.5 else -1)
    confidence = float(abs(vp[0] - 0.5) * 2)

    # Apply same adaptive thresholds as train.py
    tod = float(current_feat["time_of_day"].iloc[0]) if "time_of_day" in current_feat.columns else 0.5
    threshold = 0.015 if tod > 0.5 else 0.04
    uvxy = abs(float(current_feat["uvxy_spike"].iloc[0])) if "uvxy_spike" in current_feat.columns else 0.0
    if uvxy > 0.01:
        threshold = max(threshold - 0.015, 0.01)
    vix = float(current_feat["vix_level"].iloc[0]) if "vix_level" in current_feat.columns else 20.0
    if vix > 22:
        threshold = max(threshold - 0.005, 0.005)
    if confidence < threshold:
        confidence = 0.0

    # Feature values for logging
    feature_values = {}
    latest = current_feat.iloc[0]
    for col in feature_cols:
        val = latest.get(col, 0)
        feature_values[col] = float(val) if not pd.isna(val) else 0.0

    metadata = {
        "date": str(all_data.iloc[-1].get("date", now_et().date())),
        "price": float(all_data.iloc[-1].get("close", 0)),
        "confidence": confidence,
        "features": feature_values,
    }

    return direction, confidence, metadata


def place_trade(direction: int, bankroll: float) -> dict | None:
    """Place TQQQ or SQQQ trade."""
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestQuoteRequest

    client = _get_trading_client()
    symbol = LONG_ETF if direction == 1 else SHORT_ETF
    position_dollars = min(bankroll * IRON_LAWS.max_position_pct, IRON_LAWS.max_position_dollars)

    try:
        data_client = StockHistoricalDataClient(ALPACA_INTRADAY.api_key, ALPACA_INTRADAY.secret_key)
        quote = data_client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol))
        price = float(quote[symbol].ask_price)
        qty = max(1, int(position_dollars / price))

        client.submit_order(MarketOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        ))
        logger.info("ORDER: %s x%d @ ~$%.2f ($%.0f)", symbol, qty, price, qty * price)
        return {"symbol": symbol, "qty": qty, "estimated_price": price, "direction": direction}
    except Exception as e:
        logger.error("Order failed: %s", e)
        return None


def get_remaining_day_trades() -> int:
    """Return the number of day trades still allowed in the current 5-day rolling window.

    Alpaca's PDT protection blocks accounts under $25K from making 4+ day trades
    in 5 business days. A day trade = buying and selling the same security same day.
    """
    PDT_LIMIT = 4
    try:
        client = _get_trading_client()
        account = client.get_account()
        used = int(account.daytrade_count)
        remaining = max(PDT_LIMIT - used, 0)
        logger.info("PDT status: %d/%d day trades used, %d remaining", used, PDT_LIMIT, remaining)
        return remaining
    except Exception as e:
        logger.warning("Could not fetch day trade count: %s. Assuming 0 remaining (safe default).", e)
        return 0


def close_all_positions() -> list[dict]:
    client = _get_trading_client()
    positions = client.get_all_positions()
    closed = []
    for pos in positions:
        try:
            client.close_position(pos.symbol)
            pnl = float(pos.unrealized_pl)
            logger.info("CLOSED: %s qty=%s P&L=$%.2f", pos.symbol, pos.qty, pnl)
            closed.append({"symbol": pos.symbol, "qty": pos.qty, "pnl": pnl})
        except Exception as e:
            logger.error("Failed to close %s: %s", pos.symbol, e)
    if not positions:
        logger.info("No open positions.")
    return closed


def log_trade(entry: dict | None, exit_info: list[dict], metadata: dict) -> None:
    TRADE_LOG.parent.mkdir(parents=True, exist_ok=True)
    file_exists = TRADE_LOG.exists()
    with open(TRADE_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "hour", "action", "direction", "symbol", "qty",
            "entry_price", "exit_pnl", "confidence", "price",
        ])
        if not file_exists:
            writer.writeheader()
        total_pnl = sum(e.get("pnl", 0) for e in exit_info) if exit_info else 0
        action = "SKIP" if entry is None else ("WIN" if total_pnl > 0 else "LOSS")
        writer.writerow({
            "date": metadata.get("date", ""),
            "hour": now_et().hour,
            "action": action,
            "direction": "LONG" if entry and entry.get("direction") == 1 else ("SHORT" if entry else "NONE"),
            "symbol": entry.get("symbol", "") if entry else "",
            "qty": entry.get("qty", 0) if entry else 0,
            "entry_price": round(entry.get("estimated_price", 0), 2) if entry else 0,
            "exit_pnl": round(total_pnl, 2),
            "confidence": round(metadata.get("confidence", 0), 4),
            "price": round(metadata.get("price", 0), 2),
        })


def _log_decision(decision: str, reason: str, metadata: dict) -> None:
    """Log a structured decision point with all relevant parameters."""
    logger.info("-" * 50)
    logger.info("DECISION: %s", decision)
    logger.info("REASON:   %s", reason)
    logger.info("TIME:     %s ET", now_et().strftime("%Y-%m-%d %H:%M:%S"))
    if metadata:
        logger.info("PARAMS:   %s=$%.2f  Confidence=%.4f (%.1f%%)",
                     TARGET_SYMBOL, metadata.get("price", 0),
                     metadata.get("confidence", 0), metadata.get("confidence", 0) * 100)
        features = metadata.get("features", {})
        if features:
            logger.info("FEATURES:")
            for feat, val in features.items():
                logger.info("          %-25s = %+.6f", feat, val)
    logger.info("-" * 50)


def run_trading_session() -> None:
    logger.info("=" * 60)
    logger.info("  QQQ INTRADAY TRADING BOT — %s", now_et().strftime("%Y-%m-%d %H:%M:%S ET"))
    logger.info("=" * 60)

    t = now_et()
    if t.weekday() >= 5:
        _log_decision("NO TRADE", f"Weekend (day={t.strftime('%A')})", {})
        return

    # Log config at session start
    logger.info("CONFIG:")
    logger.info("  Target:            %s (Long: %s, Short: %s)", TARGET_SYMBOL, LONG_ETF, SHORT_ETF)
    logger.info("  Trading hours:     %s", [f"{h}:05" for h in TRADING_HOURS])
    logger.info("  Min confidence:    5.0%")
    logger.info("  Max position:      $%.0f (%.0f%% of bankroll)",
                IRON_LAWS.max_position_dollars, IRON_LAWS.max_position_pct * 100)
    logger.info("  Max trades/day:    %d", IRON_LAWS.max_trades_per_day)

    # Check for stale positions from a previous session (e.g., service restart)
    try:
        client = _get_trading_client()
        positions = client.get_all_positions()
        if positions:
            logger.warning("STALE POSITIONS from previous session — closing %d position(s):", len(positions))
            for pos in positions:
                logger.warning("  %s qty=%s avg_entry=$%s", pos.symbol, pos.qty, pos.avg_entry_price)
    except Exception:
        pass
    logger.info("Closing any existing positions before session...")
    close_all_positions()
    trades_today = 0

    # Filter to only remaining hours (handles late starts)
    current_hour = now_et().hour
    remaining_hours = [h for h in TRADING_HOURS if h >= current_hour]
    if not remaining_hours:
        logger.info("All trading hours have passed for today (current: %d:00 ET). Skipping to close.", current_hour)
    else:
        skipped = len(TRADING_HOURS) - len(remaining_hours)
        if skipped > 0:
            logger.info("Late start — skipped %d hours, remaining: %s", skipped, [f"{h}:05" for h in remaining_hours])

    for hour in remaining_hours:
        wait_until(hour, 5)  # 5 min past the hour (let bar close)

        if not is_market_open():
            _log_decision("NO TRADE", "Market not open", {})
            return

        if trades_today >= IRON_LAWS.max_trades_per_day:
            logger.info("Max trades (%d) reached. Waiting for close.", IRON_LAWS.max_trades_per_day)
            break

        # PDT guard: each buy+sell cycle = 1 day trade.
        # We need at least 1 remaining to open AND close a new position same-day.
        remaining_dt = get_remaining_day_trades()
        if remaining_dt < 1:
            _log_decision("NO TRADE", "PDT limit reached — no day trades remaining", {})
            break

        # Close existing position before new trade
        exit_info = close_all_positions()

        logger.info("--- Hour %d:00 ET ---", hour)
        logger.info("Running prediction pipeline...")
        direction, confidence, metadata = get_prediction()
        direction_label = "LONG (bullish)" if direction == 1 else "SHORT (bearish)"

        if confidence < 0.05:  # Min confidence floor
            _log_decision(
                f"SKIP — {direction_label}",
                f"Confidence {confidence:.4f} ({confidence*100:.1f}%) < threshold 5.0%",
                metadata,
            )
            log_trade(None, exit_info, metadata)
            continue

        _log_decision(
            f"TRADE — {direction_label}",
            f"Confidence {confidence:.4f} ({confidence*100:.1f}%) >= threshold 5.0%",
            metadata,
        )

        client = _get_trading_client()
        account = client.get_account()
        bankroll = float(account.equity)
        logger.info("ACCOUNT:  Equity=$%.2f  Cash=$%.2f", bankroll, float(account.cash))

        entry = place_trade(direction, bankroll)
        if entry:
            trades_today += 1
            logger.info("ORDER PLACED: %s x%d @ ~$%.2f", entry["symbol"], entry["qty"], entry["estimated_price"])
            log_trade(entry, [], metadata)
        else:
            logger.info("ORDER FAILED — no position opened.")
            log_trade(None, exit_info, metadata)

    # Close everything at 3:00 PM
    wait_until(15, 0)
    logger.info("Exit window reached at %s ET. Closing all positions...", now_et().strftime("%H:%M:%S"))
    exit_info = close_all_positions()
    total_pnl = sum(e.get("pnl", 0) for e in exit_info)
    result_label = "WIN" if total_pnl > 0 else "LOSS" if total_pnl < 0 else "FLAT"
    logger.info("=" * 60)
    logger.info("  DAY RESULT: %s — %d trades, P&L=$%.2f", result_label, trades_today, total_pnl)
    logger.info("=" * 60)


def run_continuous() -> None:
    logger.info("Starting continuous intraday trading. Ctrl+C to stop.")
    traded_today = False
    while True:
        t = now_et()
        # Trade today if we haven't yet and market is still open
        if t.weekday() < 5 and not traded_today and is_market_open():
            logger.info("Market is open and no trade yet today — running session now.")
            run_trading_session()
            traded_today = True
        # Reset flag at midnight
        if t.hour == 0:
            traded_today = False
        # Sleep until next check
        if t.weekday() < 5 and t.hour < 10:
            target = t.replace(hour=9, minute=55, second=0, microsecond=0)
            sleep_seconds = max((target - t).total_seconds(), 60)
            logger.info("Waiting for market open. Next check at %s ET.", target.strftime("%H:%M"))
            time.sleep(min(sleep_seconds, 3600))
        else:
            days_ahead = 1
            if t.weekday() == 4 and t.hour >= 16:
                days_ahead = 3
            elif t.weekday() == 5:
                days_ahead = 2
            elif t.weekday() == 6:
                days_ahead = 1
            next_day = (t + timedelta(days=days_ahead)).replace(hour=8, minute=0, second=0, microsecond=0)
            sleep_seconds = (next_day - now_et()).total_seconds()
            if sleep_seconds > 0:
                traded_today = False
                logger.info("Next session: %s. Sleeping %.1f hours.", next_day.strftime("%Y-%m-%d %H:%M ET"), sleep_seconds / 3600)
                time.sleep(min(sleep_seconds, 3600))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QQQ Intraday Trading Bot")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if not ALPACA_INTRADAY.is_configured:
        logger.error("Intraday Alpaca API keys not configured. Add INTRA_ALPACA_API_KEY to .env")
        sys.exit(1)

    if args.test:
        logger.info("TEST MODE — running prediction only (no real trades)")
        direction, confidence, metadata = get_prediction()
        direction_label = "LONG (bullish)" if direction == 1 else "SHORT (bearish)"
        would_trade = confidence >= 0.05
        action = "WOULD TRADE" if would_trade else "WOULD SKIP"
        cmp = ">=" if would_trade else "<"
        _log_decision(
            f"{action} — {direction_label}",
            f"Confidence {confidence:.4f} ({confidence*100:.1f}%) {cmp} threshold 5.0%",
            metadata,
        )
    elif args.continuous:
        run_continuous()
    else:
        run_trading_session()
