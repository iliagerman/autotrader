"""
train.py — AGENT-EDITABLE INTRADAY MODEL (Multi-Asset)

The agent can modify everything here. Predicts SPY direction over 1-hour
windows using cross-market signals (TLT, GLD, XLK, XLF, VIX).
"""
from __future__ import annotations
import logging
import sys
import time
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from prepare import load_all_data, evaluate_cross_validated, load_bar_data

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.04
BANKROLL = 10000.0
MODEL_PARAMS = {
    "n_estimators": 500,
    "max_depth": 4,
    "min_child_weight": 20,
    "reg_alpha": 3.0,
    "reg_lambda": 8.0,
    "learning_rate": 0.015,
    "subsample": 0.75,
    "colsample_bytree": 0.65,
    "gamma": 2.0,
    "random_state": 42,
    "verbosity": 0,
    "use_label_encoder": False,
    "eval_metric": "logloss",
}

def compute_features(df):
    out = df.copy()
    out["return_1"] = out["close"].pct_change(1)
    out["return_2"] = out["close"].pct_change(2)
    out["return_4"] = out["close"].pct_change(4)
    out["return_7"] = out["close"].pct_change(7)
    out["volatility_7"] = out["return_1"].rolling(7).std()
    out["rsi_14"] = _compute_rsi(out["close"], 14)
    if "vwap" in out.columns and out["vwap"].notna().any():
        out["vwap_deviation"] = (out["close"] - out["vwap"]) / out["vwap"].replace(0, np.nan)
    else:
        cw = out.groupby("date").apply(lambda g: (g["close"]*g["volume"]).cumsum()/g["volume"].cumsum(), include_groups=False).reset_index(level=0, drop=True)
        out["vwap_deviation"] = (out["close"] - cw) / cw
    out["datetime"] = pd.to_datetime(out["datetime"])
    if out["datetime"].dt.tz is not None:
        h = out["datetime"].dt.tz_convert("America/New_York").dt.hour
        m = out["datetime"].dt.tz_convert("America/New_York").dt.minute
    else:
        h, m = out["datetime"].dt.hour, out["datetime"].dt.minute
    out["time_of_day"] = (h * 60 + m - 570) / 390
    daily_open = out.groupby("date")["open"].transform("first")
    out["intraday_return"] = (out["close"] - daily_open) / daily_open
    # Previous day's close to compute overnight gap
    # Use day_end_close (actual 3PM close) from prepare.py, not the last bar in our data (2PM)
    if "day_end_close" in out.columns:
        prev_day_close = out.groupby("date")["day_end_close"].first().shift(1)
    else:
        prev_day_close = out.groupby("date")["close"].last().shift(1)
    prev_close = out["date"].map(dict(zip(prev_day_close.index, prev_day_close.values)))
    out["overnight_gap"] = (daily_open - prev_close) / prev_close.replace(0, np.nan)
    # Daily range so far as fraction of prev day's range
    daily_high = out.groupby("date")["high"].transform("cummax")
    daily_low = out.groupby("date")["low"].transform("cummin")
    prev_day_range = out.groupby("date").apply(
        lambda g: g["high"].max() - g["low"].min(), include_groups=False
    ).shift(1)
    prev_day_range = out["date"].map(dict(zip(
        prev_day_range.index, prev_day_range.values
    ))).fillna(1)
    out["range_expansion"] = (daily_high - daily_low) / prev_day_range.replace(0, 1)
    # Gap fill: how much of the gap has been filled so far
    out["gap_fill"] = np.where(
        out["overnight_gap"].abs() > 0.0001,
        (out["close"] - daily_open) / (prev_close - daily_open).replace(0, np.nan),
        0.0,
    )
    # Intraday momentum: return since daily open relative to overnight gap
    out["gap_momentum"] = out["intraday_return"] * np.sign(out["overnight_gap"].fillna(0))
    # Gap size relative to recent volatility (is this gap "big" or "small"?)
    # Use PREVIOUS days' full-day returns to avoid look-ahead
    # Use day_end_close (actual 3PM close) for accurate daily return
    if "day_end_close" in out.columns:
        prev_daily_returns = out.groupby("date").apply(
            lambda g: g["day_end_close"].iloc[0] / g["open"].iloc[0] - 1, include_groups=False
        )
    else:
        prev_daily_returns = out.groupby("date").apply(
            lambda g: g["close"].iloc[-1] / g["open"].iloc[0] - 1, include_groups=False
        )
    prev_daily_vol = prev_daily_returns.rolling(20, min_periods=5).std()
    # Map previous day's vol to each bar (shifted by 1 day)
    prev_daily_vol_shifted = prev_daily_vol.shift(1)
    daily_vol_map = dict(zip(prev_daily_vol_shifted.index, prev_daily_vol_shifted.values))
    avg_daily_move = out["date"].map(daily_vol_map).fillna(0.01)
    out["gap_vs_vol"] = out["overnight_gap"].fillna(0) / avg_daily_move.replace(0, 0.01)
    # Previous day's full-day return direction
    prev_day_return = prev_daily_returns.shift(1)
    out["prev_day_return"] = out["date"].map(dict(zip(
        prev_day_return.index, prev_day_return.values
    ))).fillna(0)
    # Consecutive gap direction (streak of up/down opens)
    gap_sign = np.sign(out["overnight_gap"].fillna(0))
    gap_streak = gap_sign.groupby((gap_sign != gap_sign.shift()).cumsum()).cumcount() + 1
    out["gap_streak"] = gap_streak * gap_sign
    out["volume_ratio"] = out["volume"] / out["volume"].rolling(20).mean()
    high_7 = out["high"].rolling(7).max()
    low_7 = out["low"].rolling(7).min()
    out["position_in_range"] = np.where((high_7-low_7)>0, (out["close"]-low_7)/(high_7-low_7), 0.5)
    # Bollinger Band features
    bb_ma = out["close"].rolling(20).mean()
    bb_std = out["close"].rolling(20).std()
    out["bb_position"] = (out["close"] - bb_ma) / (2 * bb_std.replace(0, np.nan))
    out["bb_width"] = (4 * bb_std) / bb_ma.replace(0, np.nan)
    # Stochastic oscillator (14-period)
    low_14 = out["low"].rolling(14).min()
    high_14 = out["high"].rolling(14).max()
    out["stoch_k"] = np.where((high_14-low_14)>0, (out["close"]-low_14)/(high_14-low_14), 0.5)
    out["stoch_d"] = out["stoch_k"].rolling(3).mean()
    # Volume-weighted momentum
    out["volume_momentum"] = out["return_1"].fillna(0) * out["volume_ratio"].fillna(1)
    # Volatility ratio (short vs long)
    vol_3 = out["return_1"].rolling(3).std()
    vol_14 = out["return_1"].rolling(14).std()
    out["vol_ratio"] = vol_3 / vol_14.replace(0, np.nan)
    # Cross-market
    out["tlt_return"] = out.get("tlt_return_1h", pd.Series(0, index=out.index)).fillna(0)
    out["gld_return"] = out.get("gld_return_1h", pd.Series(0, index=out.index)).fillna(0)
    out["xlk_return"] = out.get("xlk_return_1h", pd.Series(0, index=out.index)).fillna(0)
    out["xlf_return"] = out.get("xlf_return_1h", pd.Series(0, index=out.index)).fillna(0)
    out["sector_agreement"] = ((out["xlk_return"]>0)==(out["xlf_return"]>0)).astype(int)
    out["risk_signal"] = out["return_1"].fillna(0) - out["tlt_return"]
    out["gold_fear"] = out["gld_return"] - out["return_1"].fillna(0)
    out["vix_level"] = out.get("vix", pd.Series(20.0, index=out.index)).fillna(20.0)
    out["vix_term"] = out.get("vix_term_structure", pd.Series(0.9, index=out.index)).fillna(0.9)
    out["vix_stressed"] = (out["vix_term"] > 1.0).astype(int)
    # UVXY intraday vol spike detection
    out["uvxy_spike"] = out.get("uvxy_return_1h", pd.Series(0, index=out.index)).fillna(0)
    # SPY-IWM divergence: risk appetite signal
    iwm_ret = out.get("iwm_return_1h", pd.Series(0, index=out.index)).fillna(0)
    out["spy_iwm_divergence"] = out["return_1"].fillna(0) - iwm_ret
    # QQQ hourly return: tech-heavy index as leading signal
    out["qqq_return"] = out.get("qqq_return_1h", pd.Series(0, index=out.index)).fillna(0)
    # SMH (semiconductors): chips lead tech lead SPY by hours
    out["smh_return"] = out.get("smh_return_1h", pd.Series(0, index=out.index)).fillna(0)
    # HYG (high yield bonds): credit stress precedes equity drops
    out["hyg_return"] = out.get("hyg_return_1h", pd.Series(0, index=out.index)).fillna(0)
    # Close position within bar: buying/selling pressure signal
    bar_range = out["high"] - out["low"]
    out["close_position"] = np.where(bar_range > 0, (out["close"] - out["low"]) / bar_range, 0.5)
    # Trade count ratio: high count = institutional activity
    if "trade_count" in out.columns and out["trade_count"].notna().any():
        tc_avg = out["trade_count"].rolling(20).mean()
        out["trade_count_ratio"] = out["trade_count"] / tc_avg.replace(0, np.nan)
    else:
        out["trade_count_ratio"] = 1.0
    # Treasury yield: rising yields = headwind for equities
    out["tnx_yield_level"] = out.get("tnx_yield", pd.Series(4.0, index=out.index)).fillna(4.0)
    out["tnx_daily_change"] = out.get("tnx_change", pd.Series(0, index=out.index)).fillna(0)
    # XLE energy return
    out["xle_return"] = out.get("xle_return_1h", pd.Series(0, index=out.index)).fillna(0)
    # Risk-on/risk-off composite: risky assets vs safe havens
    risky = (iwm_ret + out["smh_return"] + out["hyg_return"]) / 3
    safe = (out["tlt_return"] + out["gld_return"]) / 2
    out["risk_composite"] = risky - safe
    # HYG-TLT credit spread: credit stress signal
    out["credit_spread"] = out["hyg_return"] - out["tlt_return"]
    # SMH-QQQ divergence: semis leading/lagging tech
    out["smh_qqq_diverge"] = out["smh_return"] - out["qqq_return"]
    # NEW: Cross-market breadth — how many assets agree on direction?
    signs = np.column_stack([
        (out["qqq_return"].fillna(0) > 0).astype(int),
        (out["smh_return"].fillna(0) > 0).astype(int),
        (out["hyg_return"].fillna(0) > 0).astype(int),
        (out["tlt_return"].fillna(0) < 0).astype(int),  # TLT inverse
        (iwm_ret.fillna(0) > 0).astype(int),
    ])
    out["breadth_score"] = signs.sum(axis=1) / signs.shape[1]
    # NEW: Momentum acceleration — is momentum speeding up?
    out["momentum_accel"] = out["return_1"].fillna(0) - out["return_1"].shift(1).fillna(0)
    # NEW: SPY-TLT rolling correlation (stress detector)
    out["spy_tlt_corr"] = out["return_1"].rolling(20, min_periods=5).corr(out["tlt_return"])
    # NEW: Gap interaction with volatility
    out["gap_x_uvxy"] = out["overnight_gap"].fillna(0) * out["uvxy_spike"]
    # Gap z-score: how unusual is today's gap vs recent history?
    gap_roll_mean = out["overnight_gap"].rolling(20, min_periods=5).mean()
    gap_roll_std = out["overnight_gap"].rolling(20, min_periods=5).std()
    out["gap_zscore"] = (out["overnight_gap"] - gap_roll_mean) / gap_roll_std.replace(0, np.nan)
    out["gap_zscore"] = out["gap_zscore"].fillna(0)
    # Volume surge: current bar vs expanding daily average
    daily_avg_vol = out.groupby("date")["volume"].transform(lambda x: x.expanding().mean())
    out["volume_surge"] = out["volume"] / daily_avg_vol.replace(0, 1)
    out["volume_surge"] = out["volume_surge"].fillna(1)
    # UVXY regime: above/below 20-bar average
    uvxy_ma = out["uvxy_spike"].rolling(20, min_periods=5).mean()
    uvxy_std = out["uvxy_spike"].rolling(20, min_periods=5).std()
    out["uvxy_zscore"] = (out["uvxy_spike"] - uvxy_ma) / uvxy_std.replace(0, np.nan)
    out["uvxy_zscore"] = out["uvxy_zscore"].fillna(0)
    # ES futures overnight gap signal
    out["es_overnight_gap"] = out.get("es_overnight", pd.Series(0, index=out.index)).fillna(0)
    out["es_premarket_ret"] = out.get("es_premarket", pd.Series(0, index=out.index)).fillna(0)
    # Hours remaining in trading day
    out["hours_remaining"] = 1.0 - out["time_of_day"]
    # Day trend (cumulative return so far)
    out["day_trend"] = out["intraday_return"].fillna(0)
    # NEW: Intraday return velocity — rate of change of cumulative return
    out["intraday_velocity"] = out["intraday_return"].fillna(0) - out["intraday_return"].shift(1).fillna(0)
    # NEW: Return x risk interaction — momentum confirmed/denied by cross-market
    out["return_x_risk"] = out["return_1"].fillna(0) * out["risk_composite"].fillna(0) * 100
    # NEW: TLT-UVXY divergence — flight to quality vs vol spike
    out["tlt_uvxy_diverge"] = out["tlt_return"].fillna(0) - out["uvxy_spike"].fillna(0)
    # NEW: Gap-intraday interaction — are we filling or extending the gap?
    out["gap_intraday_x"] = out["overnight_gap"].fillna(0) * out["intraday_return"].fillna(0) * 100
    # Alternative data: overnight/global signals (available from prepare.py enrichment)
    out["btc_ret"] = out.get("btc_return", pd.Series(0, index=out.index)).fillna(0)
    out["btc_5d_mom"] = out.get("btc_5d", pd.Series(0, index=out.index)).fillna(0)
    out["oil_ret"] = out.get("oil_return", pd.Series(0, index=out.index)).fillna(0)
    out["oil_5d_mom"] = out.get("oil_5d", pd.Series(0, index=out.index)).fillna(0)
    out["gold_ret"] = out.get("gold_fut_return", pd.Series(0, index=out.index)).fillna(0)
    out["usdjpy_ret"] = out.get("usdjpy_return", pd.Series(0, index=out.index)).fillna(0)
    out["japan_ret"] = out.get("japan_return", pd.Series(0, index=out.index)).fillna(0)
    out["china_ret"] = out.get("china_return", pd.Series(0, index=out.index)).fillna(0)
    out["europe_ret"] = out.get("europe_return", pd.Series(0, index=out.index)).fillna(0)
    out["move_lvl"] = out.get("move_level", pd.Series(100, index=out.index)).fillna(100)
    out["move_chg"] = out.get("move_change", pd.Series(0, index=out.index)).fillna(0)
    out["yld_spread"] = out.get("yield_spread", pd.Series(0, index=out.index)).fillna(0)
    out["spread_chg"] = out.get("spread_change", pd.Series(0, index=out.index)).fillna(0)
    # Global risk composite: crypto + oil + safe havens + global markets
    out["global_risk"] = (out["btc_ret"] + out["oil_ret"] - out["gold_ret"] + out["japan_ret"] + out["europe_ret"]) / 5
    # VIX z-score: how unusual is current VIX vs recent history?
    vix_roll_mean = out["vix_level"].rolling(20, min_periods=5).mean()
    vix_roll_std = out["vix_level"].rolling(20, min_periods=5).std()
    out["vix_zscore"] = (out["vix_level"] - vix_roll_mean) / vix_roll_std.replace(0, np.nan)
    out["vix_zscore"] = out["vix_zscore"].fillna(0)
    # Global overnight agreement: do major regions agree on direction?
    global_signs = np.column_stack([
        (out["japan_ret"].fillna(0) > 0).astype(int),
        (out["china_ret"].fillna(0) > 0).astype(int),
        (out["europe_ret"].fillna(0) > 0).astype(int),
    ])
    out["global_agreement"] = global_signs.sum(axis=1) / 3.0  # 0=all down, 1=all up
    # Overnight consensus: non-equity overnight markets directional agreement
    overnight_signs = np.column_stack([
        (out["es_overnight_gap"].fillna(0) > 0).astype(int),
        (out["btc_ret"].fillna(0) > 0).astype(int),
        (out["oil_ret"].fillna(0) > 0).astype(int),
        (out["usdjpy_ret"].fillna(0) > 0).astype(int),
        (out["gold_ret"].fillna(0) < 0).astype(int),  # gold down = risk-on
    ])
    out["overnight_consensus"] = overnight_signs.sum(axis=1) / 5.0
    # Lagged cross-market returns: what other markets did LAST hour (leading signal)
    out["smh_lag1"] = out["smh_return"].shift(1).fillna(0)
    out["qqq_lag1"] = out["qqq_return"].shift(1).fillna(0)
    out["tlt_lag1"] = out["tlt_return"].shift(1).fillna(0)
    out["hyg_lag1"] = out["hyg_return"].shift(1).fillna(0)
    # QQQ-SMH momentum divergence: semis lead QQQ, divergence = reversal signal
    out["qqq_smh_diverge"] = out["qqq_return"] - out["smh_return"]
    # Lagged divergence (last hour's divergence predicts this hour)
    out["qqq_smh_div_lag1"] = out["qqq_smh_diverge"].shift(1).fillna(0)
    # Lagged QQQ own return (mean reversion / momentum signal)
    out["return_lag1"] = out["return_1"].shift(1).fillna(0)
    # Gap x global agreement: gaps confirmed by global markets are stronger
    out["gap_x_global"] = out["overnight_gap"].fillna(0) * (out["global_agreement"] - 0.5) * 10
    # Intraday return x time: how much has moved relative to time elapsed
    out["intraday_velocity_norm"] = out["intraday_return"].fillna(0) / (out["time_of_day"].replace(0, 0.1))
    # Candlestick microstructure features
    bar_range = out["high"] - out["low"]
    bar_body = (out["close"] - out["open"]).abs()
    out["body_ratio"] = np.where(bar_range > 0, bar_body / bar_range, 0.5)
    out["upper_wick"] = np.where(bar_range > 0,
        (out["high"] - np.maximum(out["close"], out["open"])) / bar_range, 0.0)
    out["lower_wick"] = np.where(bar_range > 0,
        (np.minimum(out["close"], out["open"]) - out["low"]) / bar_range, 0.0)
    # Consecutive direction: streak of same-sign returns
    ret_sign = np.sign(out["return_1"].fillna(0))
    streak = ret_sign.groupby((ret_sign != ret_sign.shift()).cumsum()).cumcount() + 1
    out["consec_direction"] = streak * ret_sign
    # Volume-price confirmation: high volume in direction of return = confirmed move
    out["vol_price_confirm"] = out["return_1"].fillna(0) * np.log1p(out["volume_ratio"].fillna(1))
    return out

def get_feature_columns():
    return [
        # Overnight/pre-market signals (known before market open)
        "overnight_gap",
        "gap_zscore",
        "gap_vs_vol",
        "es_overnight_gap",
        "es_premarket_ret",
        "prev_day_return",
        # Previous day's conditions
        "vix_level",
        "vix_term",
        "move_lvl",
        "move_chg",
        # Global overnight signals
        "btc_ret",
        "oil_ret",
        "gold_ret",
        "usdjpy_ret",
        "japan_ret",
        "europe_ret",
        "global_agreement",
        # Bond market stress
        "yld_spread",
        "vix_zscore",
        # Cross-market momentum
        "breadth_score",
        "risk_composite",
        "overnight_consensus",
        # Intraday context
        "time_of_day",
        "intraday_return",
        "return_1",
        "uvxy_spike",
        # NEW: interaction features
        "gap_x_uvxy",
        "gap_intraday_x",
        "return_x_risk",
        "momentum_accel",
        "spy_tlt_corr",
        # Lagged cross-market signals
        "smh_lag1",
        "qqq_lag1",
        "tlt_lag1",
        "hyg_lag1",
        "qqq_smh_div_lag1",
        "return_lag1",
        "gap_x_global",
        "intraday_velocity_norm",
        # Candlestick microstructure
        "body_ratio",
        "upper_wick",
        "lower_wick",
        "consec_direction",
        "vol_price_confirm",
    ]

def _compute_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta>0, 0.0)
    loss = -delta.where(delta<0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50.0)

def train_and_predict(train_raw, val_raw):
    train_feat = compute_features(train_raw)
    val_feat = compute_features(val_raw)
    fc = [c for c in get_feature_columns() if c in train_feat.columns]
    tc = train_feat.dropna(subset=fc)
    vc = val_feat.dropna(subset=fc)
    if len(tc)<50 or len(vc)<10:
        return np.zeros(len(val_raw)), np.zeros(len(val_raw))
    tX = np.nan_to_num(tc[fc].values.astype(np.float32))
    ty = ((tc["target"].values+1)/2).astype(int)
    vX = np.nan_to_num(vc[fc].values.astype(np.float32))
    # LightGBM with regularization (no class balancing — balanced data)
    lgb_model = lgb.LGBMClassifier(
        n_estimators=450,
        max_depth=3,
        num_leaves=8,
        min_child_samples=20,
        reg_alpha=1.5,
        reg_lambda=4.0,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.7,
        colsample_bynode=0.8,
        random_state=42,
        verbosity=-1,
    )
    lgb_model.fit(tX, ty)
    vp = lgb_model.predict_proba(vX)[:,1]
    preds = np.where(vp>0.5, 1, -1)
    confs = np.abs(vp-0.5)*2
    # Simple time-adaptive threshold: lower in afternoon (more signal accumulated)
    tod = vc["time_of_day"].values if "time_of_day" in vc.columns else np.full(len(vc), 0.5)
    thresholds = np.where(tod > 0.5, 0.015, 0.04)
    # UVXY vol spike: lower threshold (clearer signal in volatile regimes)
    uvxy = np.abs(vc["uvxy_spike"].values) if "uvxy_spike" in vc.columns else np.zeros(len(vc))
    thresholds = np.where(uvxy > 0.01, np.maximum(thresholds - 0.015, 0.01), thresholds)
    # VIX-adaptive: lower threshold when VIX elevated (>22), clearer signals
    vix = vc["vix_level"].values if "vix_level" in vc.columns else np.full(len(vc), 20.0)
    thresholds = np.where(vix > 22, np.maximum(thresholds - 0.005, 0.005), thresholds)
    confs = np.where(confs >= thresholds, confs, 0.0)
    fp = np.zeros(len(val_raw))
    fc2 = np.zeros(len(val_raw))
    for i, idx in enumerate(vc.index[:len(preds)]):
        if idx < len(fp):
            fp[idx] = preds[i]
            fc2[idx] = confs[i]
    return fp, fc2

def _save_metrics(result, elapsed, feature_importances, primary_daily_stats):
    """Save latest metrics to JSON for the dashboard."""
    import json
    metrics = {
        "score": result["score"],
        "training_seconds": elapsed,
        "unseen_test": {
            "net_profit": result["net_profit"],
            "sharpe_ratio": result["sharpe_ratio"],
            "win_rate": result["win_rate"],
            "num_trades": result["num_trades"],
            "max_drawdown": result["max_drawdown"],
            "trading_days": result.get("trading_days", 0),
        },
        "cross_validation": {
            "avg_profit": result.get("cv_avg_profit", 0),
            "avg_sharpe": result.get("cv_avg_sharpe", 0),
            "avg_win_rate": result.get("cv_avg_win_rate", 0),
            "worst_drawdown": result.get("cv_worst_drawdown", 0),
            "profitable_folds": result.get("cv_profitable_folds", "?"),
            "trades_per_day": result.get("cv_trades_per_day", 0),
        },
        "feature_importances": feature_importances,
    }
    if primary_daily_stats:
        metrics["unseen_test"].update(primary_daily_stats)
    from pathlib import Path  # circular import
    metrics_path = Path(__file__).parent / "latest_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

def train_and_evaluate():
    start_time = time.time()
    all_data = load_all_data()
    if all_data.empty:
        logger.error("No data.")
        sys.exit(1)
    logger.info("Running cross-validated intraday evaluation...")
    result = evaluate_cross_validated(train_and_predict, all_data, bankroll=BANKROLL)
    elapsed = time.time() - start_time
    print(f"score: {result['score']:.6f}")
    print(f"net_profit: {result['net_profit']:.2f}")
    print(f"sharpe_ratio: {result['sharpe_ratio']:.4f}")
    print(f"win_rate: {result['win_rate']:.4f}")
    print(f"num_trades: {result['num_trades']}")
    print(f"max_drawdown: {result['max_drawdown']:.4f}")
    print(f"training_seconds: {elapsed:.1f}")
    print("\nCross-validation:")
    print(f"  Avg profit: ${result.get('cv_avg_profit',0):,.0f}")
    print(f"  Avg Sharpe: {result.get('cv_avg_sharpe',0):.2f}")
    print(f"  Avg win rate: {result.get('cv_avg_win_rate',0):.1%}")
    print(f"  Worst drawdown: {result.get('cv_worst_drawdown',0):.1%}")
    print(f"  Profitable folds: {result.get('cv_profitable_folds','?')}")
    print(f"  Trades/day: {result.get('cv_trades_per_day',0):.1f}")
    primary_daily_stats = None
    trades_df = result.get("_trades_df", pd.DataFrame())
    if not trades_df.empty and "date" in trades_df.columns:
        dp = trades_df.groupby("date")["pnl"].agg(["sum","count"])
        dp.columns = ["pnl","trades"]
        w = (dp["pnl"]>0).sum()
        t = len(dp)
        print("\nUnseen test (primary fold):")
        print(f"  {w}/{t} winning days ({w/t:.0%})")
        print(f"  Avg daily P&L: ${dp['pnl'].mean():.0f}")
        print(f"  Avg trades/day: {dp['trades'].mean():.1f}")
        primary_daily_stats = {
            "winning_days": int(w),
            "total_days": int(t),
            "win_day_rate": w / t if t > 0 else 0,
            "avg_daily_pnl": dp["pnl"].mean(),
            "avg_trades_per_day": dp["trades"].mean(),
        }
    # Feature importance (best-effort, works with any model that has feature_importances_ or coef_)
    feature_importances = []
    try:
        train_raw, val_raw = load_bar_data()
        tf = compute_features(train_raw)
        fc = [c for c in get_feature_columns() if c in tf.columns]
        tc = tf.dropna(subset=fc)
        tX = np.nan_to_num(tc[fc].values.astype(np.float32))
        ty = ((tc["target"].values+1)/2).astype(int)
        preds_tmp, _ = train_and_predict(train_raw, val_raw)
        # Re-fit a quick model just for importance (uses same logic as train_and_predict)
        from xgboost import XGBClassifier as _XGB
        _m = _XGB(max_depth=2, n_estimators=50, verbosity=0, random_state=42)
        _m.fit(tX, ty)
        top = sorted(zip(fc, _m.feature_importances_), key=lambda x: x[1], reverse=True)
        print("\nTop features:")
        for name, imp in top[:12]:
            print(f"  {name}: {imp:.4f}")
            feature_importances.append({"name": name, "importance": round(float(imp), 4)})
    except Exception as e:
        print(f"\nFeature importance unavailable: {e}")
    _save_metrics(result, elapsed, feature_importances, primary_daily_stats)
    return result

if __name__ == "__main__":
    train_and_evaluate()
