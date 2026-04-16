"""
Live paper trading bot for SPY daily options prediction.

Workflow:
  1. Wait until 10:00 AM ET
  2. Train ensemble model on all historical data
  3. Fetch today's features → prediction + confidence
  4. If confident enough, buy SPY call/put option (or SPXL/SPXS)
  5. Wait until 3:00 PM ET, close everything
  6. Log results

Usage:
  python -m bot.trader              # Run once (today's session)
  python -m bot.trader --continuous # Run every trading day
  python -m bot.trader --test       # Test prediction without waiting
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from config.iron_laws import IRON_LAWS
from config.settings import ALPACA, PROJECT_ROOT

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

TRADE_LOG = PROJECT_ROOT / "bot" / "trade_log.csv"
LOG_DIR = PROJECT_ROOT / "bot" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
DAILY_LOG_FILE = LOG_DIR / f"session_{_today_str}.log"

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


def now_et() -> datetime:
    return datetime.now(ET)


def is_market_open() -> bool:
    """Check if market is open using Alpaca's clock + calendar (handles holidays)."""
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import GetCalendarRequest
        client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)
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
        market_open = t.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = t.replace(hour=16, minute=0, second=0, microsecond=0)
        return market_open <= t <= market_close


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


def _fetch_live_spy_price() -> float:
    """Fetch current SPY price from Alpaca."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestQuoteRequest
    client = StockHistoricalDataClient(ALPACA.api_key, ALPACA.secret_key)
    quote = client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols="SPY"))
    mid = (float(quote["SPY"].ask_price) + float(quote["SPY"].bid_price)) / 2
    return mid


def get_prediction(hour: int = 10) -> tuple[int, float, dict]:
    """
    Train the full ensemble model and predict today's direction.
    Uses the exact same train_and_predict from daily/train.py.

    Args:
        hour: current evaluation hour (10-14). For hours >10, injects
              live intraday features (return_since_open, etc.)

    Returns (direction, confidence, metadata)
    """
    sys.path.insert(0, str(PROJECT_ROOT / "daily"))
    from prepare import load_all_data
    from train import (
        train_and_predict, compute_features, compute_hourly_features,
        get_feature_columns, HOURLY_EVAL,
    )

    logger.info("Loading data and training ensemble model (hour=%d)...", hour)
    all_data = load_all_data(force_refresh=True)

    # Train on all data except today, predict today
    train = all_data.iloc[:-1].reset_index(drop=True)
    today_row = all_data.iloc[-1:].reset_index(drop=True)

    # For hours > 10: inject live intraday price into today's row
    if hour > 10 and HOURLY_EVAL:
        try:
            live_price = _fetch_live_spy_price()
            today_row[f"price_{hour}"] = live_price
            # Also set earlier hour prices if missing (for return_last_hour)
            if hour > 11:
                prev_col = f"price_{hour - 1}"
                if prev_col not in today_row.columns or pd.isna(today_row[prev_col].iloc[0]):
                    today_row[prev_col] = today_row["open_10am"].iloc[0]
            today_row["price_10"] = today_row["open_10am"]
            logger.info("Live SPY price at %d:00 ET: $%.2f", hour, live_price)
        except Exception as e:
            logger.warning("Could not fetch live price: %s. Using hour=10.", e)
            hour = 10

    preds, confs = train_and_predict(train, today_row, hour=hour)

    direction = int(preds[0])
    confidence = float(confs[0])

    # Metadata for logging — compute features on full history so rolling
    # windows produce valid values for today's row
    hourly = hour > 10 and HOURLY_EVAL
    combined = pd.concat([all_data], ignore_index=True)
    featured = compute_features(combined)
    if hourly:
        featured = compute_hourly_features(featured, hour)
    feature_cols = [c for c in get_feature_columns(hourly=hourly) if c in featured.columns]
    feature_values = {}
    if not featured.empty:
        latest = featured.iloc[-1]
        for col in feature_cols:
            val = latest.get(col, 0)
            feature_values[col] = float(val) if not pd.isna(val) else 0.0

    # Entry price is the price at this hour
    price_col = "open_10am" if hour == 10 else f"price_{hour}"
    spy_price = float(today_row.iloc[0].get(price_col, today_row.iloc[0].get("open_10am", 0)))

    metadata = {
        "date": str(today_row.iloc[0].get("date", now_et().date())),
        "spy_price": spy_price,
        "vix": float(today_row.iloc[0].get("vix", 20)),
        "gap": float(today_row.iloc[0].get("gap", 0)),
        "confidence": confidence,
        "features": feature_values,
        "entry_hour": hour,
    }

    return direction, confidence, metadata


def get_spy_option_symbol(direction: int, spy_price: float) -> str:
    """Get the closest ATM SPY option."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOptionContractsRequest
    from alpaca.trading.enums import ContractType

    client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)
    contract_type = ContractType.CALL if direction == 1 else ContractType.PUT
    strike = round(spy_price)
    today = now_et().date()

    for days_ahead in range(4):
        expiry = today + timedelta(days=days_ahead)
        try:
            request = GetOptionContractsRequest(
                underlying_symbols=["SPY"],
                strike_price_gte=str(strike - 2),
                strike_price_lte=str(strike + 2),
                expiration_date_gte=expiry.isoformat(),
                expiration_date_lte=expiry.isoformat(),
                type=contract_type,
                status="active",
                limit=10,
            )
            response = client.get_option_contracts(request)
            contracts = response.option_contracts if hasattr(response, "option_contracts") else []
            if contracts:
                best = min(contracts, key=lambda c: abs(float(c.strike_price) - spy_price))
                logger.info("Selected option: %s strike=$%s exp=%s", best.symbol, best.strike_price, best.expiration_date)
                return best.symbol
        except Exception as e:
            logger.warning("Could not fetch options for %s: %s", expiry, e)
    raise RuntimeError(f"No SPY {contract_type.value} options found near strike ${strike}")


def place_trade(direction: int, spy_price: float, bankroll: float) -> dict | None:
    """Place a paper trade. Tries options first, falls back to SPXL/SPXS."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)

    # Daily uses its own position sizing (from prepare.py)
    from daily.prepare import DAILY_POSITION_PCT, DAILY_POSITION_CAP
    position_dollars = min(bankroll * DAILY_POSITION_PCT, DAILY_POSITION_CAP)

    # Try options first
    try:
        option_symbol = get_spy_option_symbol(direction, spy_price)
        from alpaca.data.historical import OptionHistoricalDataClient
        from alpaca.data.requests import OptionLatestQuoteRequest
        data_client = OptionHistoricalDataClient(ALPACA.api_key, ALPACA.secret_key)
        quote = data_client.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=option_symbol))
        mid_price = (float(quote[option_symbol].ask_price) + float(quote[option_symbol].bid_price)) / 2
        if mid_price <= 0:
            raise ValueError("Invalid option price")
        num_contracts = max(1, int(position_dollars / (mid_price * 100)))
        client.submit_order(MarketOrderRequest(
            symbol=option_symbol, qty=num_contracts, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        ))
        logger.info("OPTIONS ORDER: %s x%d @ ~$%.2f", option_symbol, num_contracts, mid_price)
        return {"type": "option", "symbol": option_symbol, "qty": num_contracts, "estimated_price": mid_price, "direction": direction}
    except Exception as e:
        logger.warning("Options failed: %s. Falling back to ETF.", e)

    # Fallback: SPXL/SPXS
    symbol = "SPXL" if direction == 1 else "SPXS"
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestQuoteRequest
        data_client = StockHistoricalDataClient(ALPACA.api_key, ALPACA.secret_key)
        quote = data_client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol))
        price = float(quote[symbol].ask_price)
        qty = max(1, int(position_dollars / price))
        client.submit_order(MarketOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
        ))
        logger.info("ETF ORDER: %s x%d @ ~$%.2f", symbol, qty, price)
        return {"type": "etf", "symbol": symbol, "qty": qty, "estimated_price": price, "direction": direction}
    except Exception as e:
        logger.error("ETF order also failed: %s", e)
        return None


def close_all_positions() -> list[dict]:
    from alpaca.trading.client import TradingClient
    client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)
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
            "date", "action", "direction", "symbol", "qty",
            "entry_price", "exit_pnl", "confidence", "spy_price", "vix", "gap",
        ])
        if not file_exists:
            writer.writeheader()
        total_pnl = sum(e.get("pnl", 0) for e in exit_info) if exit_info else 0
        action = "SKIP" if entry is None else ("WIN" if total_pnl > 0 else "LOSS")
        writer.writerow({
            "date": metadata.get("date", ""),
            "action": action,
            "direction": "CALL" if entry and entry.get("direction") == 1 else ("PUT" if entry else "NONE"),
            "symbol": entry.get("symbol", "") if entry else "",
            "qty": entry.get("qty", 0) if entry else 0,
            "entry_price": round(entry.get("estimated_price", 0), 2) if entry else 0,
            "exit_pnl": round(total_pnl, 2),
            "confidence": round(metadata.get("confidence", 0), 4),
            "spy_price": round(metadata.get("spy_price", 0), 2),
            "vix": round(metadata.get("vix", 0), 1),
            "gap": round(metadata.get("gap", 0), 4),
        })


def _log_decision(decision: str, reason: str, metadata: dict) -> None:
    """Log a structured decision point with all relevant parameters."""
    logger.info("-" * 50)
    logger.info("DECISION: %s", decision)
    logger.info("REASON:   %s", reason)
    logger.info("TIME:     %s ET", now_et().strftime("%Y-%m-%d %H:%M:%S"))
    if metadata:
        logger.info("PARAMS:   SPY=$%.2f  VIX=%.1f  Gap=%.4f (%.3f%%)",
                     metadata.get("spy_price", 0), metadata.get("vix", 0),
                     metadata.get("gap", 0), metadata.get("gap", 0) * 100)
        logger.info("          Confidence=%.4f (%.1f%%)",
                     metadata.get("confidence", 0), metadata.get("confidence", 0) * 100)
        features = metadata.get("features", {})
        if features:
            logger.info("FEATURES:")
            for feat, val in features.items():
                logger.info("          %-25s = %+.6f", feat, val)
    logger.info("-" * 50)


EVAL_HOURS = [10, 11, 12, 13, 14]  # Re-evaluate every hour until 3 PM close


def run_trading_session() -> None:
    logger.info("=" * 60)
    logger.info("  SPY DAILY TRADING BOT — %s", now_et().strftime("%Y-%m-%d %H:%M:%S ET"))
    logger.info("=" * 60)

    # Log iron laws parameters at session start
    logger.info("CONFIG:")
    logger.info("  Min confidence:     %.1f%%", IRON_LAWS.min_confidence * 100)
    logger.info("  Max position:       $%.0f (%.0f%% of bankroll)",
                IRON_LAWS.max_position_dollars, IRON_LAWS.max_position_pct * 100)
    logger.info("  Max daily loss:     %.1f%%", IRON_LAWS.max_daily_loss_pct * 100)
    logger.info("  Max trades/day:     %d", IRON_LAWS.max_trades_per_day)
    logger.info("  Stop loss:          %.0f%%", IRON_LAWS.stop_loss_pct * 100)
    logger.info("  Take profit:        %.0f%%", IRON_LAWS.take_profit_pct * 100)
    logger.info("  Eval hours:         %s", [f"{h}:00" for h in EVAL_HOURS])

    t = now_et()
    if t.weekday() >= 5:
        _log_decision("NO TRADE", f"Weekend (day={t.strftime('%A')})", {})
        return

    # Check for stale positions from a previous session (e.g., service restart)
    try:
        from alpaca.trading.client import TradingClient
        client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)
        positions = client.get_all_positions()
        if positions:
            logger.warning("STALE POSITIONS from previous session — closing %d position(s):", len(positions))
            for pos in positions:
                logger.warning("  %s qty=%s avg_entry=$%s", pos.symbol, pos.qty, pos.avg_entry_price)
    except Exception:
        pass
    logger.info("Closing any existing positions before session...")
    close_all_positions()

    # Filter to remaining hours (handles late starts)
    current_hour = now_et().hour
    remaining_hours = [h for h in EVAL_HOURS if h >= current_hour]
    if not remaining_hours:
        logger.info("All eval hours have passed (current: %d:00 ET). Skipping to close.", current_hour)
    else:
        skipped = len(EVAL_HOURS) - len(remaining_hours)
        if skipped > 0:
            logger.info("Late start — skipped %d hours, remaining: %s", skipped, [f"{h}:00" for h in remaining_hours])

    entry = None
    for hour in remaining_hours:
        wait_until(hour, 0)

        if not is_market_open():
            _log_decision("NO TRADE", "Market not open (holiday?)", {})
            return

        logger.info("=== Eval window %d:00 ET ===", hour)
        logger.info("Running prediction pipeline (hour=%d)...", hour)
        direction, confidence, metadata = get_prediction(hour=hour)

        logger.info("Prediction complete.")
        direction_label = "CALL (bullish)" if direction == 1 else "PUT (bearish)"

        if confidence < IRON_LAWS.min_confidence:
            _log_decision(
                f"SKIP — {direction_label}",
                f"Confidence {confidence:.4f} ({confidence*100:.1f}%) < threshold {IRON_LAWS.min_confidence:.4f} ({IRON_LAWS.min_confidence*100:.1f}%)",
                metadata,
            )
            log_trade(None, [], metadata)
            continue

        # Confident enough — place the trade
        _log_decision(
            f"TRADE — {direction_label}",
            f"Confidence {confidence:.4f} ({confidence*100:.1f}%) >= threshold {IRON_LAWS.min_confidence:.4f} ({IRON_LAWS.min_confidence*100:.1f}%)",
            metadata,
        )

        from alpaca.trading.client import TradingClient
        client = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True)
        account = client.get_account()
        bankroll = float(account.equity)
        logger.info("ACCOUNT:  Equity=$%.2f  Cash=$%.2f  Buying Power=$%.2f",
                     bankroll, float(account.cash), float(account.buying_power))

        from daily.prepare import DAILY_POSITION_PCT, DAILY_POSITION_CAP
        position_size = min(bankroll * DAILY_POSITION_PCT, DAILY_POSITION_CAP)
        logger.info("SIZING:   Position=$%.2f (%.0f%% of $%.2f, capped at $%.0f)",
                     position_size, DAILY_POSITION_PCT * 100, bankroll, DAILY_POSITION_CAP)

        entry = place_trade(direction, metadata["spy_price"], bankroll)
        if not entry:
            logger.info("ORDER FAILED — no position opened. Will retry next hour.")
            log_trade(None, [], metadata)
            continue

        logger.info("ORDER PLACED: %s %s x%s @ ~$%.2f",
                     entry["type"].upper(), entry["symbol"], entry["qty"], entry["estimated_price"])

        # Verify the order actually resulted in a position (guards against
        # orders placed when market is unexpectedly closed)
        time.sleep(5)
        try:
            positions = client.get_all_positions()
            if not positions:
                logger.warning("ORDER placed but NO POSITION found after 5s — order may not have filled. Skipping hold.")
                log_trade(None, [], metadata)
                entry = None
                continue
        except Exception:
            pass  # If check fails, proceed with hold as normal

        logger.info("Holding position until 3:00 PM ET...")
        break  # Trade placed — stop evaluating, hold until close

    # Close everything at 3:00 PM
    wait_until(15, 0)
    logger.info("Exit window reached at %s ET. Closing positions...", now_et().strftime("%H:%M:%S"))
    exit_info = close_all_positions()

    if entry:
        log_trade(entry, exit_info, metadata)
        total_pnl = sum(e.get("pnl", 0) for e in exit_info)
        result_label = "WIN" if total_pnl > 0 else "LOSS" if total_pnl < 0 else "FLAT"
        logger.info("=" * 60)
        logger.info("  DAY RESULT: %s $%.2f", result_label, total_pnl)
        logger.info("=" * 60)
    else:
        logger.info("=" * 60)
        logger.info("  DAY RESULT: NO TRADE — skipped all %d eval windows", len(EVAL_HOURS))
        logger.info("=" * 60)


def run_continuous() -> None:
    logger.info("Starting continuous daily trading. Ctrl+C to stop.")
    traded_today = False
    while True:
        t = now_et()
        # Trade today if we haven't yet and market is still open (handles late starts)
        if t.weekday() < 5 and not traded_today and is_market_open():
            logger.info("Market is open and no trade yet today — running session now.")
            run_trading_session()
            traded_today = True
        # Reset flag at midnight
        if t.hour == 0:
            traded_today = False
        # Sleep until next check
        if t.weekday() < 5 and t.hour < 10:
            # Before market: wait for 10 AM
            target = t.replace(hour=9, minute=55, second=0, microsecond=0)
            sleep_seconds = max((target - t).total_seconds(), 60)
            logger.info("Waiting for market open. Next check at %s ET.", target.strftime("%H:%M"))
            time.sleep(min(sleep_seconds, 3600))
        else:
            # After market or weekend: sleep until next trading day 8 AM
            days_ahead = 1
            if t.weekday() == 4 and t.hour >= 16:
                days_ahead = 3  # Friday after close -> Monday
            elif t.weekday() == 5:
                days_ahead = 2  # Saturday -> Monday
            elif t.weekday() == 6:
                days_ahead = 1  # Sunday -> Monday
            next_day = (t + timedelta(days=days_ahead)).replace(hour=8, minute=0, second=0, microsecond=0)
            sleep_seconds = (next_day - now_et()).total_seconds()
            if sleep_seconds > 0:
                traded_today = False
                logger.info("Next session: %s. Sleeping %.1f hours.", next_day.strftime("%Y-%m-%d %H:%M ET"), sleep_seconds / 3600)
                time.sleep(min(sleep_seconds, 3600))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPY Daily Trading Bot")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if not ALPACA.is_configured:
        logger.error("Alpaca API keys not configured.")
        sys.exit(1)

    if args.test:
        logger.info("TEST MODE — running prediction at each hour (no real trades)")
        for hour in EVAL_HOURS:
            direction, confidence, metadata = get_prediction(hour=hour)
            direction_label = "CALL (bullish)" if direction == 1 else "PUT (bearish)"
            would_trade = confidence >= IRON_LAWS.min_confidence
            action = "WOULD TRADE" if would_trade else "WOULD SKIP"
            cmp = ">=" if would_trade else "<"
            _log_decision(
                f"[{hour}:00] {action} — {direction_label}",
                f"Confidence {confidence:.4f} ({confidence*100:.1f}%) {cmp} threshold {IRON_LAWS.min_confidence:.4f} ({IRON_LAWS.min_confidence*100:.1f}%)",
                metadata,
            )
            if would_trade:
                logger.info("Would enter at %d:00 — stopping hourly scan.", hour)
                break
    elif args.continuous:
        run_continuous()
    else:
        run_trading_session()
