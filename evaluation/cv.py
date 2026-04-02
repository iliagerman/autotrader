"""
Shared walk-forward cross-validation and scoring.

Used by both daily and intraday systems. Each system provides:
  - Its own fold dates and primary split dates
  - Its own evaluate_single_fn(predictions, confidences, val_data, bankroll) -> dict
  - The evaluate_single_fn must return a dict with at least:
      net_profit, sharpe_ratio, win_rate, num_trades, max_drawdown, trading_days

This module handles:
  - Running the CV loop
  - Computing averaged metrics
  - The scoring formula with penalties
  - Rejecting models that don't trade consistently
"""

from __future__ import annotations

import numpy as np
import pandas as pd


MIN_TRADES_PER_FOLD = 10  # Must make at least this many trades in every fold


def run_cross_validation(
    train_predict_fn,
    evaluate_single_fn,
    all_data: pd.DataFrame,
    folds: list[tuple[str, str, str]],
    primary_train_end: str,
    primary_val_end: str,
    date_column: str = "date",
    bankroll: float = 10000.0,
) -> dict:
    """
    Run walk-forward cross-validation with shared scoring.

    Args:
        train_predict_fn: function(train_df, val_df) -> (predictions, confidences)
        evaluate_single_fn: function(predictions, confidences, val_df, bankroll) -> dict
        all_data: full DataFrame
        folds: list of (train_start, train_end, val_end) date strings
        primary_train_end: date string for primary fold train cutoff
        primary_val_end: date string for primary fold val cutoff
        date_column: column name containing dates
        bankroll: starting capital
    """
    # Ensure date column is datetime for comparison
    dates = pd.to_datetime(all_data[date_column])

    fold_results = []

    for i, (train_start, train_end, val_end) in enumerate(folds):
        train = all_data[
            (dates >= train_start) & (dates < train_end)
        ].copy().reset_index(drop=True)
        val = all_data[
            (dates >= train_end) & (dates < val_end)
        ].copy().reset_index(drop=True)

        if len(train) < 100 or len(val) < 20:
            continue

        preds, confs = train_predict_fn(train, val)
        result = evaluate_single_fn(preds, confs, val, bankroll)
        result["fold"] = i + 1
        fold_results.append(result)

    # Primary fold (most recent unseen data)
    primary_train = all_data[dates < primary_train_end].copy().reset_index(drop=True)
    primary_val = all_data[
        (dates >= primary_train_end) & (dates < primary_val_end)
    ].copy().reset_index(drop=True)

    primary = None
    if len(primary_train) > 0 and len(primary_val) > 0:
        preds, confs = train_predict_fn(primary_train, primary_val)
        primary_result = evaluate_single_fn(preds, confs, primary_val, bankroll)
        primary_result["fold"] = "primary"
        fold_results.append(primary_result)
        primary = primary_result

    if not fold_results:
        return {"score": -999, "net_profit": 0, "num_trades": 0}

    cv_folds = [r for r in fold_results if r["fold"] != "primary"]
    if primary is None:
        primary = next((r for r in fold_results if r["fold"] == "primary"), None)

    return _compute_score(cv_folds, primary)


def _compute_score(cv_folds: list[dict], primary: dict | None) -> dict:
    """Compute the composite score from CV fold results and primary fold."""
    avg_profit = np.mean([r["net_profit"] for r in cv_folds]) if cv_folds else 0
    avg_sharpe = np.mean([r["sharpe_ratio"] for r in cv_folds]) if cv_folds else 0
    avg_win_rate = np.mean([r["win_rate"] for r in cv_folds]) if cv_folds else 0
    avg_trades = np.mean([r["num_trades"] for r in cv_folds]) if cv_folds else 0
    worst_drawdown = min(r["max_drawdown"] for r in cv_folds) if cv_folds else 0
    profitable_folds = sum(1 for r in cv_folds if r["net_profit"] > 0)

    trading_days = np.mean([r.get("trading_days", 1) for r in cv_folds]) if cv_folds else 1
    trades_per_day = avg_trades / max(trading_days, 1)

    # Reject models that don't trade consistently across all folds
    folds_with_trades = sum(1 for r in cv_folds if r["num_trades"] >= MIN_TRADES_PER_FOLD)
    primary_trades = primary["num_trades"] if primary else 0
    if folds_with_trades < len(cv_folds) or primary_trades < MIN_TRADES_PER_FOLD:
        return _build_result(
            score=-999,
            cv_folds=cv_folds,
            primary=primary,
            avg_profit=avg_profit,
            avg_sharpe=avg_sharpe,
            avg_win_rate=avg_win_rate,
            avg_trades=avg_trades,
            worst_drawdown=worst_drawdown,
            profitable_folds=profitable_folds,
            trades_per_day=trades_per_day,
            trading_days=trading_days,
        )

    # Score = profit * win_rate_bonus * Sharpe_bonus
    # This rewards models that make money WITH high win rate
    primary_profit = primary["net_profit"] if primary else 0
    primary_sharpe = primary["sharpe_ratio"] if primary else 0
    primary_win_rate = primary["win_rate"] if primary else 0.5

    # Score = profit * win_rate_bonus - drawdown_cost
    # Profit and win rate drive the score up, drawdown subtracts from it
    # Number of trades has NO effect on score

    # Win rate bonus: 50% = 1.0x, 55% = 1.15x, 60% = 1.30x (capped at 1.5x)
    win_bonus = 1.0 + min(max(0, (primary_win_rate - 0.50)) * 3.0, 0.5)
    score = primary_profit * win_bonus

    # Sharpe bonus: small consistency reward
    score += primary_sharpe * 20.0

    # Drawdown cost: subtract proportional to drawdown severity
    # -10% drawdown subtracts 10% of profit, -20% subtracts 20%, etc.
    dd_cost = abs(worst_drawdown) * primary_profit
    score -= dd_cost

    return _build_result(
        score=score,
        cv_folds=cv_folds,
        primary=primary,
        avg_profit=avg_profit,
        avg_sharpe=avg_sharpe,
        avg_win_rate=avg_win_rate,
        avg_trades=avg_trades,
        worst_drawdown=worst_drawdown,
        profitable_folds=profitable_folds,
        trades_per_day=trades_per_day,
        trading_days=trading_days,
    )


def _build_result(
    score, cv_folds, primary,
    avg_profit, avg_sharpe, avg_win_rate, avg_trades,
    worst_drawdown, profitable_folds, trades_per_day, trading_days,
) -> dict:
    """Build the standard result dict."""
    return {
        "score": score,
        "net_profit": primary["net_profit"] if primary else avg_profit,
        "sharpe_ratio": primary["sharpe_ratio"] if primary else avg_sharpe,
        "win_rate": primary["win_rate"] if primary else avg_win_rate,
        "num_trades": int(primary["num_trades"] if primary else avg_trades),
        "max_drawdown": primary["max_drawdown"] if primary else worst_drawdown,
        "cv_avg_profit": avg_profit,
        "cv_avg_sharpe": avg_sharpe,
        "cv_avg_win_rate": avg_win_rate,
        "cv_profitable_folds": f"{profitable_folds}/{len(cv_folds)}",
        "cv_worst_drawdown": worst_drawdown,
        "cv_trades_per_day": trades_per_day,
        "trading_days": primary.get("trading_days", 0) if primary else trading_days,
        "_trades_df": primary.get("_trades_df", pd.DataFrame()) if primary else pd.DataFrame(),
    }
