"""
Evaluation metrics for the AutoResearch ratchet.

These are used by prepare.py to score each experiment.
The agent CANNOT modify these — they live in prepare.py's domain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def net_profit(trades: pd.DataFrame) -> float:
    """
    Total profit after all costs.

    trades DataFrame must have columns:
      - entry_price: what we paid for the option
      - exit_price: what we sold/settled for
      - quantity: number of contracts
      - entry_spread_cost: bid-ask cost at entry
      - exit_spread_cost: bid-ask cost at exit
      - commission: per-contract commission
    """
    if trades.empty:
        return 0.0
    gross = (trades["exit_price"] - trades["entry_price"]) * trades["quantity"] * 100
    costs = (
        trades["entry_spread_cost"]
        + trades["exit_spread_cost"]
        + trades["commission"] * trades["quantity"]
    )
    return float((gross - costs).sum())


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """
    Annualized Sharpe ratio from daily returns.
    Uses 252 trading days per year.
    """
    if daily_returns.empty or daily_returns.std() == 0:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess = daily_returns - daily_rf
    return float(np.sqrt(252) * excess.mean() / excess.std())


def sortino_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.05) -> float:
    """
    Like Sharpe but only penalizes downside volatility.
    Better metric for strategies with asymmetric payoffs (options).
    """
    if daily_returns.empty:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess = daily_returns - daily_rf
    downside = excess[excess < 0]
    if downside.empty or downside.std() == 0:
        return float("inf") if excess.mean() > 0 else 0.0
    return float(np.sqrt(252) * excess.mean() / downside.std())


def information_coefficient(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """
    Rank correlation between predicted direction and actual returns.
    IC > 0.05 is considered useful. IC > 0.10 is very strong.
    This is the most stable metric for the ratchet (low noise).
    """
    if len(predictions) < 10:
        return 0.0
    pred_ranks = pd.Series(predictions).rank()
    actual_ranks = pd.Series(actuals).rank()
    correlation = pred_ranks.corr(actual_ranks)
    return float(correlation) if not np.isnan(correlation) else 0.0


def max_drawdown(equity_curve: pd.Series) -> float:
    """
    Maximum peak-to-trough decline as a fraction (negative number).
    """
    if equity_curve.empty:
        return 0.0
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    return float(drawdown.min())


def win_rate(trades: pd.DataFrame) -> float:
    """Fraction of trades that were profitable."""
    if trades.empty:
        return 0.0
    pnl = (trades["exit_price"] - trades["entry_price"]) * trades["quantity"] * 100
    return float((pnl > 0).mean())


def profit_factor(trades: pd.DataFrame) -> float:
    """Gross profits / gross losses. > 1.0 means profitable."""
    if trades.empty:
        return 0.0
    pnl = (trades["exit_price"] - trades["entry_price"]) * trades["quantity"] * 100
    gross_profit = pnl[pnl > 0].sum()
    gross_loss = abs(pnl[pnl < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)


def calmar_ratio(total_return: float, max_dd: float) -> float:
    """Annual return / max drawdown. Higher is better."""
    if max_dd == 0:
        return 0.0
    return float(total_return / abs(max_dd))


def deflated_sharpe(
    observed_sharpe: float,
    n_trials: int,
    n_observations: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Deflated Sharpe Ratio — adjusts for multiple testing.

    Returns the probability that the observed Sharpe is a false positive
    given the number of experiments tried. Values > 0.95 are significant.

    Based on Bailey & López de Prado (2014).
    """
    from scipy import stats

    if n_trials <= 1 or n_observations <= 1:
        return 1.0

    # Expected max Sharpe under null (from order statistics)
    e_max_sharpe = stats.norm.ppf(1 - 1 / n_trials) * np.sqrt(1 / n_observations)

    # Standard error of Sharpe
    se_sharpe = np.sqrt(
        (1 - skewness * observed_sharpe + (kurtosis - 1) / 4 * observed_sharpe**2)
        / (n_observations - 1)
    )

    if se_sharpe == 0:
        return 1.0

    # Test statistic
    z = (observed_sharpe - e_max_sharpe) / se_sharpe
    return float(stats.norm.cdf(z))


def compute_all_metrics(
    trades: pd.DataFrame,
    daily_returns: pd.Series,
    equity_curve: pd.Series,
    predictions: np.ndarray | None = None,
    actuals: np.ndarray | None = None,
    n_trials: int = 1,
) -> dict[str, float]:
    """Compute all metrics and return as a dictionary."""
    total_pnl = net_profit(trades)
    mdd = max_drawdown(equity_curve)
    sr = sharpe_ratio(daily_returns)

    result = {
        "net_profit": total_pnl,
        "sharpe_ratio": sr,
        "sortino_ratio": sortino_ratio(daily_returns),
        "max_drawdown": mdd,
        "win_rate": win_rate(trades),
        "profit_factor": profit_factor(trades),
        "calmar_ratio": calmar_ratio(total_pnl, mdd),
        "num_trades": len(trades),
    }

    if predictions is not None and actuals is not None:
        result["information_coefficient"] = information_coefficient(
            predictions, actuals
        )

    if n_trials > 1 and len(daily_returns) > 1:
        result["deflated_sharpe"] = deflated_sharpe(
            sr,
            n_trials,
            len(daily_returns),
            skewness=float(daily_returns.skew()),
            kurtosis=float(daily_returns.kurtosis() + 3),
        )

    return result
