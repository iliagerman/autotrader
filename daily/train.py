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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from prepare import load_all_data, evaluate_cross_validated

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════
# CONFIGURATION — The agent tunes these
# ════════════════════════════════════════════════════════

CONFIDENCE_THRESHOLD = 0.05
USE_OPTIONS = True  # Options trading mode — MUST stay True
BANKROLL = 10000.0
HOURLY_EVAL = True  # Enable hourly re-evaluation in backtester

MODEL_PARAMS = {
    "C": 0.02,  # L2 regularization (slightly less for feature subsets)
    "penalty": "l2",
    "solver": "lbfgs",
    "max_iter": 1000,
    "random_state": 42,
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

    # WARNING: first_30min_range in prepare.py is approximated as 30% of FULL DAY
    # range (uses daily high/low which contain future data). Do NOT use as a feature.
    # Use gap_abs as a proxy for opening volatility instead.
    out["opening_range_pct"] = out["gap"].abs()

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

    # Previous day's volume ratio (today's volume_ratio uses full-day volume = leakage)
    out["prev_volume_ratio"] = out["volume_ratio"].shift(1)

    # Volume trend (use shifted volume_ratio to avoid full-day volume leakage)
    out["volume_trend_5d"] = out["prev_volume_ratio"].rolling(5).mean()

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

    # VIX volatility: how volatile is VIX itself (volatility of volatility)
    out["vix_vol"] = out["vix_change_1d"].rolling(5).std()

    # VIX * realized vol interaction: confirms crisis when both agree
    out["vix_x_rvol"] = out["vix"] * out["realized_vol_5d"]

    # VIX squared: captures non-linear VIX-return relationship (curvature)
    out["vix_squared"] = out["vix"] ** 2

    # Realized vol squared: extreme realized vol has different effect than moderate
    out["rvol_squared"] = out["realized_vol_5d"] ** 2

    # ── VIX regime flag ──
    out["vix_extreme"] = (prev_vix > 25).astype(float)

    # ── Volume ratio momentum (use shifted to avoid full-day volume leakage) ──
    prev_vol_ratio = out["prev_volume_ratio"]
    vol_ratio_5d = prev_vol_ratio.rolling(5).mean()
    vol_ratio_10d = prev_vol_ratio.rolling(10).mean()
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

    # ── Interaction: gap * vix momentum ──
    out["gap_x_vix_change"] = out["gap"] * out["vix_change_5d"]

    # ── Interaction: zscore * bollinger (extreme mean reversion setups) ──
    out["zscore_x_bollinger"] = out["zscore_20d"] * (out["bollinger_position"] - 0.5)

    # ── Gold futures return (safe-haven signal, already shifted in enrichment) ──
    if "gold_fut_return" in out.columns:
        out["gold_fut_return_feat"] = out["gold_fut_return"]

    # ── Yield spread (10Y-2Y term structure) ──
    if "yield_spread" in out.columns:
        prev_spread = out["yield_spread"].shift(1)
        out["yield_spread_feat"] = prev_spread
        out["spread_change_feat"] = out["spread_change"] if "spread_change" in out.columns else 0.0

    # ── Europe session return (most recent pre-US data) ──
    if "europe_return" in out.columns:
        out["europe_return_feat"] = out["europe_return"]

    # ── BTC return (global risk proxy, crypto crash = stocks drop) ──
    if "btc_return" in out.columns:
        out["btc_return_feat"] = out["btc_return"]

    # ── Oil return (inflation/geopolitical signal) ──
    if "oil_return" in out.columns:
        out["oil_return_feat"] = out["oil_return"]

    # ── USD/JPY return (carry trade = risk appetite) ──
    if "usdjpy_return" in out.columns:
        out["usdjpy_return_feat"] = out["usdjpy_return"]

    # ── Japan session return (Asia sentiment) ──
    if "japan_return" in out.columns:
        out["japan_return_feat"] = out["japan_return"]

    # ── China return (China risk factor) ──
    if "china_return" in out.columns:
        out["china_return_feat"] = out["china_return"]

    # ── MOVE index (bond volatility, spikes = equity drops) ──
    # Already shifted by 1 day in enrichment.py — no additional shift needed
    if "move_change" in out.columns:
        out["move_change_feat"] = out["move_change"]

    # ── Global risk composite: average of available overnight signals ──
    # Combines multiple noisy signals into one cleaner feature
    global_signals = []
    for col in ["europe_return", "japan_return", "btc_return", "oil_return"]:
        if col in out.columns:
            global_signals.append(out[col].fillna(0))
    if global_signals:
        out["global_risk"] = sum(global_signals) / len(global_signals)
    else:
        out["global_risk"] = 0.0

    return out


def get_feature_columns(hourly: bool = False) -> list[str]:
    """
    Return the list of feature columns to use for training.
    The agent can add/remove columns here.
    """
    base = [
        "gap",
        "vix",
        "prev_day_return",
        "realized_vol_5d",
        "zscore_20d",
        "bollinger_position",
        "vix_change_5d",
        "open_vs_prev_range",
        "gap_x_vix_change",
        "vol_risk_premium",
        "global_risk",
        "vix_vol",
        "vix_x_rvol",
        "vix_squared",
        "rvol_squared",
    ]
    if hourly:
        base += [
            "return_since_open",
            "hours_remaining",
            "return_last_hour",
        ]
    return base


def compute_hourly_features(df: pd.DataFrame, hour: int) -> pd.DataFrame:
    """
    Compute features that change based on entry hour.

    At hour X, we know prices at open through price_X.
    These features capture intraday movement available at decision time.
    """
    out = df.copy()

    if hour == 10:
        # At 10 AM, no intraday movement yet
        out["return_since_open"] = 0.0
        out["hours_remaining"] = 1.0
        out["return_last_hour"] = 0.0
    else:
        price_col = f"price_{hour}"
        prev_price_col = f"price_{hour - 1}" if hour > 11 else "price_10"

        if price_col in out.columns:
            out["return_since_open"] = np.where(
                out["open_930"] > 0,
                (out[price_col] - out["open_930"]) / out["open_930"],
                0.0,
            )
        else:
            out["return_since_open"] = 0.0

        out["hours_remaining"] = (15 - hour) / 5.0

        if price_col in out.columns and prev_price_col in out.columns:
            out["return_last_hour"] = np.where(
                out[prev_price_col] > 0,
                (out[price_col] - out[prev_price_col]) / out[prev_price_col],
                0.0,
            )
        else:
            out["return_last_hour"] = 0.0

    return out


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

def train_and_predict(train_raw: pd.DataFrame, val_raw: pd.DataFrame, hour: int = 10):
    """
    The core function: feature engineering + train + predict.
    Called once per CV fold by evaluate_cross_validated().

    Args:
        train_raw: training data
        val_raw: validation data
        hour: entry hour (10-14). When >10, adds intraday features.

    Returns (predictions, confidences) arrays.
    """
    hourly = hour > 10

    # Compute features on combined data so val gets proper rolling window
    # warm-up from the tail of the train set (matches live production behavior).
    # No leakage: all features are backward-looking (shift, rolling, ewm).
    n_train = len(train_raw)
    combined = pd.concat([train_raw, val_raw], ignore_index=True)
    combined_featured = compute_features(combined)

    # Add hourly features if evaluating a later hour
    if hourly:
        combined_featured = compute_hourly_features(combined_featured, hour)
        # For training data: simulate hourly features at hour=10 (no intraday info)
        # This way the model learns what "no intraday movement" looks like
        # and can contrast it with actual intraday movement in val data
        train_hourly = compute_hourly_features(
            combined_featured.iloc[:n_train].copy(), 10
        )
        val_hourly = compute_hourly_features(
            combined_featured.iloc[n_train:].copy(), hour
        )
        combined_featured = pd.concat([train_hourly, val_hourly], ignore_index=True)

    train_featured = combined_featured.iloc[:n_train].copy()
    val_featured = combined_featured.iloc[n_train:].reset_index(drop=True)

    feature_cols = get_feature_columns(hourly=hourly)
    feature_cols = [c for c in feature_cols if c in train_featured.columns]

    train_clean = train_featured.dropna(subset=feature_cols)
    val_clean = val_featured.dropna(subset=feature_cols)

    if len(train_clean) < 50 or len(val_clean) < 1:
        return np.zeros(len(val_raw)), np.zeros(len(val_raw))

    train_X = np.nan_to_num(train_clean[feature_cols].values.astype(np.float32))
    train_y = ((train_clean["target"].values + 1) / 2).astype(int)
    val_X = np.nan_to_num(val_clean[feature_cols].values.astype(np.float32))

    # Standardize features for logistic regression
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_X)
    val_X = scaler.transform(val_X)

    # Diverse feature-subset ensemble: 3 models with different feature groups
    # Each model sees a different subset for genuine prediction diversity
    n_base = 15  # number of base (non-hourly) features
    feature_subsets = [
        [0, 1, 2, 3, 4, 7, 10, 11, 12, 13, 14],   # gap, vix, prev_day_return, realized_vol_5d, zscore_20d, open_vs_prev_range, global_risk, vix_vol, vix_x_rvol, vix_squared, rvol_squared
        [0, 3, 5, 6, 7, 8, 9],    # gap, realized_vol_5d, bollinger_position, vix_change_5d, open_vs_prev_range, gap_x_vix_change, vol_risk_premium
        [0, 1, 2, 5, 6, 7, 10],   # gap, vix, prev_day_return, bollinger_position, vix_change_5d, open_vs_prev_range, global_risk
    ]
    # If hourly features present, append them to each subset
    if hourly:
        hourly_indices = list(range(n_base, len(feature_cols)))
        feature_subsets = [s + hourly_indices for s in feature_subsets]

    # Level-1: Train sub-models on full training data for val predictions
    all_proba = []
    for subset_idx in feature_subsets:
        valid_idx_sub = [i for i in subset_idx if i < train_X.shape[1]]
        params = {**MODEL_PARAMS}
        m = LogisticRegression(**params)
        m.fit(train_X[:, valid_idx_sub], train_y)
        all_proba.append(m.predict_proba(val_X[:, valid_idx_sub])[:, 1])

    # Level-2: Stacking meta-model trained on inner CV out-of-fold predictions
    from sklearn.model_selection import KFold
    meta_train = np.zeros((len(train_y), len(feature_subsets)))
    kf = KFold(n_splits=3, shuffle=False)
    for _, (inner_tr, inner_val) in enumerate(kf.split(train_X)):
        for sub_i, subset_idx in enumerate(feature_subsets):
            valid_idx_sub = [i for i in subset_idx if i < train_X.shape[1]]
            m = LogisticRegression(**{**MODEL_PARAMS})
            m.fit(train_X[inner_tr][:, valid_idx_sub], train_y[inner_tr])
            meta_train[inner_val, sub_i] = m.predict_proba(
                train_X[inner_val][:, valid_idx_sub]
            )[:, 1]
    meta_model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    meta_model.fit(meta_train, train_y)

    # Apply meta-model to val predictions
    val_meta = np.column_stack(all_proba)
    val_proba = meta_model.predict_proba(val_meta)[:, 1]
    proba_std = np.std(all_proba, axis=0)
    predictions = np.where(val_proba > 0.5, 1, -1)
    raw_conf = np.abs(val_proba - 0.5) * 2
    # Reduce confidence when models disagree (std > 0.05 starts reducing)
    agreement_factor = np.clip(1.0 - proba_std * 10, 0.0, 1.0)
    confidences = raw_conf * agreement_factor
    confidences = np.where(confidences >= CONFIDENCE_THRESHOLD, confidences, 0.0)

    # VIX-adaptive gap filter: wider threshold in high vol, tighter in calm
    val_gaps = val_clean["gap"].values[:len(predictions)]
    val_vix = val_clean["vix"].values[:len(predictions)]
    gap_threshold = 0.002 * np.clip(val_vix / 20.0, 0.5, 2.0)  # 0.1% to 0.4%
    gap_continuation = (val_gaps > gap_threshold) & (predictions > 0) | (val_gaps < -gap_threshold) & (predictions < 0)
    confidences = np.where(gap_continuation, 0.0, confidences)

    # Zscore filter: skip only extreme overextension continuation (z > 2.0)
    val_zscore = val_clean["zscore_20d"].values[:len(predictions)]
    zscore_extreme = (val_zscore > 2.0) & (predictions > 0) | (val_zscore < -2.0) & (predictions < 0)
    confidences = np.where(zscore_extreme, 0.0, confidences)

    # Bollinger extremity filter: skip continuation when price at Bollinger band edge
    val_boll = val_clean["bollinger_position"].values[:len(predictions)]
    boll_extreme = (val_boll > 0.9) & (predictions > 0) | (val_boll < 0.1) & (predictions < 0)
    confidences = np.where(boll_extreme, 0.0, confidences)

    # VIX crisis dampening: reduce position size in extreme volatility
    high_vix = val_vix > 30
    confidences = np.where(high_vix, confidences * 0.5, confidences)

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

    if HOURLY_EVAL:
        logger.info("Running 5-fold walk-forward CV with HOURLY re-evaluation...")
        from prepare import evaluate_hourly_cross_validated
        result = evaluate_hourly_cross_validated(train_and_predict, all_data, bankroll=BANKROLL)
    else:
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
        # Show entry hour distribution for hourly eval
        if "entry_hour" in trades_df.columns:
            print("\n  Entry hour distribution:")
            for h, count in trades_df["entry_hour"].value_counts().sort_index().items():
                print(f"    {h}:00 ET: {count} trades")

    return result


if __name__ == "__main__":
    train_and_evaluate()
