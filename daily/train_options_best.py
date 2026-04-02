"""
train.py — AGENT-EDITABLE MODEL AND STRATEGY

╔══════════════════════════════════════════════════════════╗
║  THE AGENT CAN MODIFY EVERYTHING IN THIS FILE.          ║
║  This is the Karpathy AutoResearch sandbox.              ║
║  Changes are kept if net_profit improves, reverted if not║
╚══════════════════════════════════════════════════════════╝

The agent may change:
  - Feature engineering (add/remove/transform features)
  - Model type and hyperparameters
  - Confidence threshold and trading logic
  - Whether to use options or SPXL
  - Sample weighting, label definitions, ensembles
  - Anything in this file

The agent must NOT change prepare.py or evaluation/*.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from prepare import load_all_data, evaluate_cross_validated

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════
# CONFIGURATION — The agent tunes these
# ════════════════════════════════════════════════════════

CONFIDENCE_THRESHOLD = 0.28
USE_OPTIONS = True  # IRON LAW: NEVER change this. We trade OPTIONS only.
BANKROLL = 10000.0

MODEL_PARAMS = {
    "max_depth": 2,
    "n_estimators": 700,
    "learning_rate": 0.015,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 2,
    "reg_alpha": 0.4,
    "reg_lambda": 1.8,
    "random_state": 42,
    "verbose": -1,
    "is_unbalance": True,
}


# ════════════════════════════════════════════════════════
# FEATURE ENGINEERING — The agent designs these
# ════════════════════════════════════════════════════════

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features from raw daily data.

    The agent can add, remove, or transform any features here.

    Raw columns available:
        date, open_930, open_10am, close_3pm, high, low,
        high_after_entry, low_after_entry, volume,
        first_30min_range, first_30min_direction, gap,
        volume_ratio, vix, target, actual_return

    RULES:
      - NEVER use close_3pm, high_after_entry, low_after_entry, target,
        or actual_return as features — these contain future information.
      - Only use data available BEFORE 10:00 AM on the trading day.
      - Use .shift(1) for any column derived from prior day's close/high/low.
    """
    out = df.copy()

    # ── Opening session features (available at 10 AM) ──
    # gap: overnight price change (already in raw data)
    # first_30min_range: volatility of first 30 min (already in raw data)
    # first_30min_direction: up or down in first 30 min (already in raw data)

    # Opening range as fraction of price
    out["opening_range_pct"] = out["first_30min_range"]

    # Where does 10AM price sit relative to PREVIOUS day's range?
    prev_high = out["high"].shift(1)
    prev_low = out["low"].shift(1)
    out["open_vs_prev_range"] = np.where(
        (prev_high - prev_low) > 0,
        (out["open_10am"] - prev_low) / (prev_high - prev_low),
        0.5,
    )

    # ── Momentum features (using PREVIOUS days only) ──
    prev_close = out["close_3pm"].shift(1)

    out["prev_day_return"] = out["actual_return"].shift(1)
    out["prev_2day_return"] = out["actual_return"].shift(1) + out["actual_return"].shift(2)
    out["five_day_return"] = prev_close.pct_change(5)
    out["ten_day_return"] = prev_close.pct_change(10)

    # Realized volatility (5-day, from previous returns)
    out["realized_vol_5d"] = out["actual_return"].shift(1).rolling(5).std()

    # RSI(14) on previous closes
    out["rsi_14"] = _compute_rsi(prev_close, period=14)

    # Distance from 20-day SMA
    sma_20 = prev_close.rolling(20).mean()
    out["dist_from_sma20"] = (prev_close - sma_20) / sma_20

    # Bollinger Band position
    bb_std = prev_close.rolling(20).std()
    bb_upper = sma_20 + 2 * bb_std
    bb_lower = sma_20 - 2 * bb_std
    out["bollinger_position"] = np.where(
        (bb_upper - bb_lower) > 0,
        (prev_close - bb_lower) / (bb_upper - bb_lower),
        0.5,
    )

    # Volume trend
    out["volume_trend_5d"] = out["volume_ratio"].rolling(5).mean()

    # ── Mean reversion z-score ──
    sma_20_std = prev_close.rolling(20).std()
    out["zscore_20d"] = np.where(
        sma_20_std > 0,
        (prev_close - sma_20) / sma_20_std,
        0.0,
    )

    # ── ATR (Average True Range, 14-day) ──
    prev_close_atr = out["close_3pm"].shift(1)
    prev_high = out["high"].shift(1)
    prev_low = out["low"].shift(1)
    prev_close_2 = out["close_3pm"].shift(2)
    tr = pd.concat([
        prev_high - prev_low,
        (prev_high - prev_close_2).abs(),
        (prev_low - prev_close_2).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    out["atr_pct"] = out["atr_14"] / prev_close_atr

    # ── MACD (12/26 EMA on previous closes) ──
    ema_12 = prev_close.ewm(span=12, adjust=False).mean()
    ema_26 = prev_close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema_12 - ema_26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_histogram"] = out["macd"] - out["macd_signal"]

    # ── VIX features ──
    # CRITICAL: VIX "close" from yfinance is END-OF-DAY, which contains
    # today's market move. We MUST shift by 1 day to avoid look-ahead bias.
    prev_vix = out["vix"].shift(1)
    out["vix"] = prev_vix  # Override with previous day's VIX
    out["vix_change_1d"] = prev_vix.pct_change(1)
    out["vix_change_5d"] = prev_vix.pct_change(5)

    # Implied vs realized vol spread (crude VRP proxy)
    out["vol_risk_premium"] = prev_vix / 100 / np.sqrt(252) - out["realized_vol_5d"]

    # ── VIX regime flag ──
    out["vix_extreme"] = (prev_vix > 25).astype(float)

    # ── Volume ratio momentum (difference of short vs long moving avg) ──
    vol_ratio_5d = out["volume_ratio"].rolling(5).mean()
    vol_ratio_10d = out["volume_ratio"].rolling(10).mean()
    out["vol_ratio_momentum"] = vol_ratio_5d - vol_ratio_10d

    # ── Consecutive direction streak ──
    out["consecutive_direction"] = _consecutive_count(out["target"].shift(1))

    # ── Range vs ATR (actual range relative to expected) ──
    prev_range = out["high"].shift(1) - out["low"].shift(1)
    out["range_vs_atr"] = np.where(out["atr_14"] > 0, prev_range / out["atr_14"], 1.0)

    # ── Gap features ──
    out["gap_abs"] = out["gap"].abs()
    # Gap z-score: how unusual is today's gap relative to recent history?
    gap_mean_20 = out["gap"].rolling(20).mean()
    gap_std_20 = out["gap"].rolling(20).std()
    out["gap_zscore"] = np.where(gap_std_20 > 0, (out["gap"] - gap_mean_20) / gap_std_20, 0.0)

    # ── Interaction: gap * vix ──
    out["gap_x_vix"] = out["gap"] * out["vix"]

    # ── Gold futures return (safe-haven signal, already shifted in enrichment) ──
    if "gold_fut_return" in out.columns:
        out["gold_fut_return_feat"] = out["gold_fut_return"]

    # ── Yield spread (10Y-2Y term structure) ──
    if "yield_spread" in out.columns:
        prev_spread = out["yield_spread"].shift(1)
        out["yield_spread_feat"] = prev_spread
        out["spread_change_feat"] = out["spread_change"].shift(1) if "spread_change" in out.columns else 0.0

    return out


def get_feature_columns() -> list[str]:
    """
    Return the list of feature columns to use for training.
    The agent can add/remove columns here.
    """
    return [
        # Opening session
        "gap",
        "first_30min_range",
        "open_vs_prev_range",
        # Momentum
        "prev_day_return",
        "prev_2day_return",
        "rsi_14",
        "bollinger_position",
        # Volume
        "volume_ratio",
        "volume_trend_5d",
        # VIX
        "vix",
        "vix_change_5d",
        "vol_risk_premium",
        # MACD
        "macd_signal",
        # Interaction
        "gap_x_vix",
        # Gap z-score
        "gap_zscore",
        # Medium-term trend
        "five_day_return",
        # Streak
        "consecutive_direction",
        # Mean reversion
        "zscore_20d",
        # Range
        "range_vs_atr",
        # Alternative data
        "gold_fut_return_feat",
        # Term structure
        "yield_spread_feat",
        "spread_change_feat",
    ]


# ════════════════════════════════════════════════════════
# HELPER FUNCTIONS — The agent can modify or add these
# ════════════════════════════════════════════════════════

def _compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _consecutive_count(series: pd.Series) -> pd.Series:
    result = []
    count = 0
    prev = 0
    for val in series:
        if pd.isna(val):
            result.append(0)
            continue
        if val == prev:
            count += int(val)
        else:
            count = int(val)
        result.append(count)
        prev = val
    return pd.Series(result, index=series.index)


# ════════════════════════════════════════════════════════
# TRAINING LOOP
# ════════════════════════════════════════════════════════

def train_and_predict(train_raw: pd.DataFrame, val_raw: pd.DataFrame):
    """
    The core function: feature engineering + train + predict.
    Called once per CV fold by evaluate_cross_validated().

    Returns (predictions, confidences) arrays.
    """
    train_featured = compute_features(train_raw)
    val_featured = compute_features(val_raw)

    feature_cols = get_feature_columns()
    feature_cols = [c for c in feature_cols if c in train_featured.columns]

    train_clean = train_featured.dropna(subset=feature_cols)
    val_clean = val_featured.dropna(subset=feature_cols)

    if len(train_clean) < 50 or len(val_clean) < 10:
        return np.zeros(len(val_raw)), np.zeros(len(val_raw))

    train_X = np.nan_to_num(train_clean[feature_cols].values.astype(np.float32))
    train_y = ((train_clean["target"].values + 1) / 2).astype(int)
    val_X = np.nan_to_num(val_clean[feature_cols].values.astype(np.float32))

    # Ensemble: 2 LGBMs + 1 LogisticRegression for diversity
    val_proba = np.zeros(len(val_X))
    for seed in [42, 123]:
        params = {**MODEL_PARAMS, "random_state": seed}
        model = LGBMClassifier(**params)
        model.fit(train_X, train_y)
        val_proba += model.predict_proba(val_X)[:, 1]

    scaler = StandardScaler()
    train_X_scaled = scaler.fit_transform(train_X)
    val_X_scaled = scaler.transform(val_X)
    lr = LogisticRegression(C=0.5, l1_ratio=1.0, solver='saga', max_iter=1000, random_state=42)
    lr.fit(train_X_scaled, train_y)
    val_proba += lr.predict_proba(val_X_scaled)[:, 1]

    val_proba /= 3
    predictions = np.where(val_proba > 0.5, 1, -1)
    confidences = np.abs(val_proba - 0.5) * 2
    confidences = np.where(confidences >= CONFIDENCE_THRESHOLD, confidences, 0.0)

    # Scale down confidence in high-volatility regimes to reduce drawdown
    if "realized_vol_5d" in val_clean.columns:
        vol = val_clean["realized_vol_5d"].values[:len(confidences)]
        vol_median = np.nanmedian(vol)
        vol_ratio = np.where(vol > 0, vol_median / np.clip(vol, vol_median * 0.5, None), 1.0)
        vol_scale = np.clip(vol_ratio, 0.3, 1.0)
        confidences = confidences * vol_scale

    # Pad to match val_raw length (some rows dropped by dropna)
    full_preds = np.zeros(len(val_raw))
    full_confs = np.zeros(len(val_raw))
    valid_idx = val_clean.index[:len(predictions)]
    for i, idx in enumerate(valid_idx):
        if idx < len(full_preds):
            full_preds[idx] = predictions[i]
            full_confs[idx] = confidences[i]

    return full_preds, full_confs


def train_and_evaluate() -> dict:
    start_time = time.time()

    # Load all data and run cross-validated evaluation
    all_data = load_all_data()
    if all_data.empty:
        logger.error("No data available.")
        sys.exit(1)

    logger.info("Running 5-fold walk-forward cross-validation...")
    result = evaluate_cross_validated(train_and_predict, all_data, bankroll=BANKROLL)

    elapsed = time.time() - start_time

    # Print results
    print(f"score: {result['score']:.4f}")
    print(f"net_profit: {result['net_profit']:.2f}")
    print(f"sharpe_ratio: {result['sharpe_ratio']:.4f}")
    print(f"win_rate: {result['win_rate']:.4f}")
    print(f"max_drawdown: {result['max_drawdown']:.4f}")
    print(f"num_trades: {result['num_trades']}")
    print(f"training_seconds: {elapsed:.1f}")

    # Cross-validation summary
    print("\nCross-validation:")
    print(f"  Avg profit across folds: ${result.get('cv_avg_profit', 0):,.0f}")
    print(f"  Avg Sharpe across folds: {result.get('cv_avg_sharpe', 0):.2f}")
    print(f"  Avg win rate: {result.get('cv_avg_win_rate', 0):.1%}")
    print(f"  Worst drawdown: {result.get('cv_worst_drawdown', 0):.1%}")
    print(f"  Profitable folds: {result.get('cv_profitable_folds', '?')}")

    # Daily P&L for primary fold
    trades_df = result.get("_trades_df", pd.DataFrame())
    if not trades_df.empty:
        winning_days = (trades_df["pnl"] > 0).sum()
        losing_days = (trades_df["pnl"] < 0).sum()
        print("\nPrimary fold daily P&L:")
        print(f"  Winning days: {winning_days}/{len(trades_df)} ({winning_days/len(trades_df):.0%})")
        if winning_days > 0:
            print(f"  Avg win: ${trades_df[trades_df['pnl'] > 0]['pnl'].mean():,.0f}")
        if losing_days > 0:
            print(f"  Avg loss: ${trades_df[trades_df['pnl'] < 0]['pnl'].mean():,.0f}")

    return result


if __name__ == "__main__":
    train_and_evaluate()
