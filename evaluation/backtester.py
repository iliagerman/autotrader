"""
Walk-forward backtester with realistic options simulation.

This simulates the "one trade per day" strategy:
  1. At ~10:00 AM, model predicts SPY direction for the day
  2. If confident, buy a SPY call (bullish) or put (bearish) option
  3. Hold until ~3:00 PM, then close
  4. Log the P&L

Options P&L is approximated using Black-Scholes delta + theta decay,
rather than requiring actual historical options chain data.
This makes the system work with free SPY price data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.iron_laws import IRON_LAWS


def estimate_option_pnl(
    spy_entry_price: float,
    spy_exit_price: float,
    direction: int,
    hold_hours: float,
    vix: float,
    option_cost: float,
) -> float:
    """
    Estimate P&L of a short-dated ATM SPY option.

    Uses simplified Black-Scholes approximation:
    - ATM option delta ≈ 0.50
    - Gamma exposure amplifies moves
    - Theta decay costs ~0.5-1% per hour on 0DTE options

    Args:
        spy_entry_price: SPY price when we enter
        spy_exit_price: SPY price when we exit
        direction: +1 for call (bullish), -1 for put (bearish)
        hold_hours: how long we held
        vix: current VIX level (annualized implied vol)
        option_cost: what we paid for the option ($)

    Returns:
        P&L in dollars (positive = profit)
    """
    spy_move_dollars = (spy_exit_price - spy_entry_price) * direction
    spy_move_pct = spy_move_dollars / spy_entry_price

    # ATM SPY option pricing:
    # An ATM option with ~1-3 DTE costs roughly 0.5-1.5% of SPY price
    # At SPY ~$540, that's about $2.70-$8.10 per share ($270-$810 per contract)
    # We model the option premium as a fraction of SPY price
    # Scale premium by VIX: higher vol = more expensive options
    vix_scalar = max(vix, 10) / 20.0  # VIX 20 = baseline, VIX 40 = 2x premium
    option_premium_per_share = spy_entry_price * 0.008 * vix_scalar

    # Number of shares controlled by our position
    num_shares = option_cost / option_premium_per_share

    # Delta P&L: ATM delta ≈ 0.50, so option moves $0.50 per $1 SPY move
    delta = 0.50
    delta_pnl = delta * spy_move_dollars * num_shares

    # Gamma boost: for larger moves, delta increases (convexity benefit)
    daily_vol = vix / 100 / np.sqrt(252)
    if abs(spy_move_pct) > daily_vol * 0.5:
        gamma_pnl = 0.15 * abs(spy_move_dollars) * num_shares
    else:
        gamma_pnl = 0.0

    # Theta decay: ATM option loses ~$0.10-0.30 per share per hour for short-dated
    theta_per_share_per_hour = option_premium_per_share * 0.03  # ~3% of premium/hour
    theta_cost = theta_per_share_per_hour * hold_hours * num_shares

    # Net P&L
    pnl = delta_pnl + gamma_pnl - theta_cost

    # Cap losses at option cost (can't lose more than you paid)
    pnl = max(pnl, -option_cost)

    return pnl


def simulate_spxl_pnl(
    spy_entry_price: float,
    spy_exit_price: float,
    direction: int,
    position_size: float,
) -> float:
    """
    Simulate P&L of a 3x leveraged ETF (SPXL/SPXS) trade.
    Simpler alternative to options — no theta decay, no complexity.

    Args:
        spy_entry_price: SPY price at entry
        spy_exit_price: SPY price at exit
        direction: +1 for SPXL (bullish), -1 for SPXS (bearish)
        position_size: dollars invested

    Returns:
        P&L in dollars
    """
    spy_return = (spy_exit_price - spy_entry_price) / spy_entry_price
    leveraged_return = spy_return * 3 * direction
    return position_size * leveraged_return


def run_backtest(
    daily_data: pd.DataFrame,
    predictions: np.ndarray,
    confidences: np.ndarray,
    bankroll: float = 1000.0,
    use_options: bool = True,
    confidence_threshold: float | None = None,
    stop_loss_pct: float | None = None,
    position_pct: float | None = None,
    position_cap: float | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Run walk-forward backtest.

    Args:
        daily_data: DataFrame with columns:
            - date, open_10am, close_3pm, high, low, vix, volume
        predictions: array of +1 (bullish) or -1 (bearish) per day
        confidences: array of model confidence (0-1) per day
        bankroll: starting capital
        use_options: True for options, False for SPXL/SPXS
        confidence_threshold: override minimum confidence
        stop_loss_pct: override stop loss

    Returns:
        (trades_df, daily_returns, equity_curve)
    """
    conf_threshold = confidence_threshold or IRON_LAWS.min_confidence

    trades = []
    equity = [bankroll]
    daily_pnl_list = []
    current_bankroll = bankroll
    daily_loss_total = 0.0
    trades_today = 0
    current_date = None

    for i in range(len(daily_data)):
        row = daily_data.iloc[i]
        date = row["date"] if "date" in row.index else daily_data.index[i]

        # Reset daily counters on new day
        if date != current_date:
            current_date = date
            daily_loss_total = 0.0
            trades_today = 0

        # Skip if confidence too low
        if confidences[i] < conf_threshold:
            daily_pnl_list.append(0.0)
            equity.append(current_bankroll)
            continue

        # Iron Laws checks
        if trades_today >= IRON_LAWS.max_trades_per_day:
            daily_pnl_list.append(0.0)
            equity.append(current_bankroll)
            continue

        valid, _ = IRON_LAWS.validate_daily_loss(daily_loss_total, current_bankroll)
        if not valid:
            daily_pnl_list.append(0.0)
            equity.append(current_bankroll)
            continue

        # Position sizing (use overrides if provided)
        pos_pct = position_pct or IRON_LAWS.max_position_pct
        pos_cap = position_cap or IRON_LAWS.max_position_dollars
        position_size = min(current_bankroll * pos_pct, pos_cap)
        if position_size < 10:  # Don't trade if position too small
            daily_pnl_list.append(0.0)
            equity.append(current_bankroll)
            continue

        direction = predictions[i]
        spy_entry = row["open_10am"]
        spy_exit = row["close_3pm"]
        vix = row.get("vix", 20.0)

        # Simulate intraday stop loss using high/low
        # For options: 50% option loss ≈ 1-2% adverse SPY move (with delta ~0.5)
        # Stock stop level = option_premium_pct / delta = ~0.008 / 0.5 = ~1.6%
        stock_stop_pct = 0.016  # ~1.6% adverse stock move triggers option stop
        stopped_out = False
        if direction == 1:  # Bullish — stop if price drops too much
            worst_price = row.get("low_after_entry", row.get("low", spy_entry))
            worst_move = (worst_price - spy_entry) / spy_entry
            if worst_move < -stock_stop_pct:
                stopped_out = True
                spy_exit = spy_entry * (1 - stock_stop_pct)
        else:  # Bearish — stop if price rises too much
            worst_price = row.get("high_after_entry", row.get("high", spy_entry))
            worst_move = (worst_price - spy_entry) / spy_entry
            if worst_move > stock_stop_pct:
                stopped_out = True
                spy_exit = spy_entry * (1 + stock_stop_pct)

        # Compute P&L
        hold_hours = 5.0  # 10 AM to 3 PM
        if use_options:
            pnl = estimate_option_pnl(
                spy_entry, spy_exit, direction, hold_hours, vix, position_size
            )
        else:
            pnl = simulate_spxl_pnl(spy_entry, spy_exit, direction, position_size)

        # Bid-ask spread cost (realistic)
        spread_cost = position_size * 0.02  # ~2% round-trip for ATM SPY options
        if not use_options:
            spread_cost = position_size * 0.001  # ~0.1% for SPXL shares
        pnl -= spread_cost

        # Record trade
        trades.append(
            {
                "date": date,
                "direction": direction,
                "spy_entry": spy_entry,
                "spy_exit": spy_exit,
                "confidence": confidences[i],
                "entry_price": position_size / 100,  # "per contract"
                "exit_price": (position_size + pnl) / 100,
                "quantity": 1,
                "entry_spread_cost": spread_cost / 2,
                "exit_spread_cost": spread_cost / 2,
                "commission": 0.0,  # Alpaca is commission-free
                "pnl": pnl,
                "stopped_out": stopped_out,
                "use_options": use_options,
            }
        )

        current_bankroll += pnl
        daily_loss_total += min(pnl, 0)
        trades_today += 1
        daily_pnl_list.append(pnl)
        equity.append(current_bankroll)

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=[
            "date", "direction", "spy_entry", "spy_exit", "confidence",
            "entry_price", "exit_price", "quantity", "entry_spread_cost",
            "exit_spread_cost", "commission", "pnl", "stopped_out", "use_options",
        ]
    )

    daily_returns = pd.Series(daily_pnl_list, name="daily_pnl")
    if bankroll > 0:
        daily_returns = daily_returns / bankroll  # Convert to returns

    equity_curve = pd.Series(equity, name="equity")

    return trades_df, daily_returns, equity_curve


def run_hourly_backtest(
    daily_data: pd.DataFrame,
    train_data: pd.DataFrame,
    train_predict_fn,
    hours: list[int] | None = None,
    bankroll: float = 1000.0,
    use_options: bool = True,
    confidence_threshold: float | None = None,
    position_pct: float | None = None,
    position_cap: float | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Multi-hour backtest: try each hour in sequence, enter on first confident signal.

    Pre-computes predictions for the entire validation set at each hour (one model
    training per hour), then iterates through days to pick the first confident signal.

    Args:
        daily_data: validation DataFrame (one row per day)
        train_data: training DataFrame passed to train_predict_fn
        train_predict_fn: fn(train_df, val_df, hour) -> (predictions, confidences)
        hours: entry hours to try [10, 11, 12, 13, 14]
        bankroll: starting capital
        use_options: True for options, False for SPXL/SPXS
        confidence_threshold: minimum confidence to trade
        position_pct: fraction of bankroll per trade
        position_cap: max dollars per trade
    """
    if hours is None:
        hours = [10, 11, 12, 13, 14]

    conf_threshold = confidence_threshold or IRON_LAWS.min_confidence
    pos_pct = position_pct or IRON_LAWS.max_position_pct
    pos_cap = position_cap or IRON_LAWS.max_position_dollars

    # Batch predict: train once per hour, predict entire val set
    hourly_preds = {}
    hourly_confs = {}
    for hour in hours:
        preds, confs = train_predict_fn(train_data, daily_data, hour)
        hourly_preds[hour] = preds
        hourly_confs[hour] = confs

    trades = []
    equity = [bankroll]
    daily_pnl_list = []
    current_bankroll = bankroll

    for i in range(len(daily_data)):
        row = daily_data.iloc[i]
        date = row["date"] if "date" in row.index else daily_data.index[i]
        day_pnl = 0.0

        for hour in hours:
            # Get entry price for this hour
            price_col = "open_10am" if hour == 10 else f"price_{hour}"
            if price_col not in row.index or pd.isna(row.get(price_col)):
                continue

            spy_entry = float(row[price_col])

            # Use pre-computed predictions
            preds = hourly_preds[hour]
            confs = hourly_confs[hour]

            if i >= len(preds) or confs[i] < conf_threshold:
                continue

            direction = int(preds[i])
            confidence = float(confs[i])

            # Position sizing
            position_size = min(current_bankroll * pos_pct, pos_cap)
            if position_size < 10:
                continue

            spy_exit = float(row["close_3pm"])

            # Stop-loss using per-hour high/low
            high_col = "high_after_entry" if hour == 10 else f"high_after_{hour}"
            low_col = "low_after_entry" if hour == 10 else f"low_after_{hour}"
            stock_stop_pct = 0.016
            stopped_out = False

            if direction == 1:
                worst_price = float(row.get(low_col, row.get("low", spy_entry)))
                if not pd.isna(worst_price):
                    worst_move = (worst_price - spy_entry) / spy_entry
                    if worst_move < -stock_stop_pct:
                        stopped_out = True
                        spy_exit = spy_entry * (1 - stock_stop_pct)
            else:
                worst_price = float(row.get(high_col, row.get("high", spy_entry)))
                if not pd.isna(worst_price):
                    worst_move = (worst_price - spy_entry) / spy_entry
                    if worst_move > stock_stop_pct:
                        stopped_out = True
                        spy_exit = spy_entry * (1 + stock_stop_pct)

            # P&L with correct hold hours (less theta for later entries)
            hold_hours = max(15 - hour, 1)
            if use_options:
                vix = float(row.get("vix", 20.0))
                pnl = estimate_option_pnl(
                    spy_entry, spy_exit, direction, hold_hours, vix, position_size
                )
            else:
                pnl = simulate_spxl_pnl(spy_entry, spy_exit, direction, position_size)

            # Spread cost
            spread_cost = position_size * (0.02 if use_options else 0.001)
            pnl -= spread_cost

            trades.append({
                "date": date,
                "direction": direction,
                "spy_entry": spy_entry,
                "spy_exit": spy_exit,
                "confidence": confidence,
                "entry_price": position_size / 100,
                "exit_price": (position_size + pnl) / 100,
                "quantity": 1,
                "entry_spread_cost": spread_cost / 2,
                "exit_spread_cost": spread_cost / 2,
                "commission": 0.0,
                "pnl": pnl,
                "stopped_out": stopped_out,
                "use_options": use_options,
                "entry_hour": hour,
            })

            day_pnl = pnl
            current_bankroll += pnl
            break  # First confident signal wins

        daily_pnl_list.append(day_pnl)
        equity.append(current_bankroll)

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=[
            "date", "direction", "spy_entry", "spy_exit", "confidence",
            "entry_price", "exit_price", "quantity", "entry_spread_cost",
            "exit_spread_cost", "commission", "pnl", "stopped_out", "use_options",
            "entry_hour",
        ]
    )

    daily_returns = pd.Series(daily_pnl_list, name="daily_pnl")
    if bankroll > 0:
        daily_returns = daily_returns / bankroll

    equity_curve = pd.Series(equity, name="equity")

    return trades_df, daily_returns, equity_curve
