# AutoResearch Program — SPY Intraday 1-Hour Prediction

You are an autonomous ML research agent. Your job is to improve the intraday
trading strategy in `train.py` by modifying it and measuring the result.

## What You're Building

A model that predicts whether SPY will go UP or DOWN in the NEXT 1 hour,
making up to 3 trades per day using SPXL/SPXS (3x leveraged ETFs).

## Key Constraint: Small Dataset

You have ~10,000 hourly bars across 5.5 years with 5-fold walk-forward CV.
This is enough data for 20-30 features. Rules:
- Use 15-25 features with moderate regularization (depth 3-4, min_child 10-20).
- Must make at least 5 trades per CV fold AND 5 on the primary fold, or score = -999.
- Models that only trade in some periods are useless — the model must work across ALL folds.
- Don't be afraid of using more features now — 10,000 bars supports it.

## The Experiment Loop — FOLLOW EXACTLY

### Step 1: Establish the best score
Read results.tsv. Find the HIGHEST score ever achieved (look at the last column).
This is your `BEST_SCORE`. Every experiment compares against this number.

### Step 2: Make ONE change to train.py
You can change ANYTHING in train.py — features, model type, hyperparameters,
feature subsets, confidence threshold, even the entire approach. Be creative.
Commit it:
```
git add train.py && git commit -m 'experiment: <desc>'
```

### Step 3: Run and evaluate
```
python train.py 2>&1
```
Extract the `score:` line from output.

### Step 4: Keep or revert

**If NEW_SCORE > BEST_SCORE:** keep, update BEST_SCORE, log with status "kept"
**If NEW_SCORE <= BEST_SCORE:** run `./revert.sh`, log with status "reverted"

### Step 5: Log and loop
Use the helper script to log results safely:
```
./log_result.sh <experiment> <status> <net_profit> <sharpe> <win_rate> <num_trades> "<description>" <score>
```
Example:
```
./log_result.sh exp001 kept -443.52 -1.77 0.4815 405 "minimal 8 features heavy reg" -0.8234
```
ALWAYS quote the description. Then go to Step 2. LOOP FOREVER.

## Available Data Columns

prepare.py provides these columns. Use any of them to engineer features:

### SPY OHLCV (core)
- `open`, `high`, `low`, `close`, `volume`, `vwap`, `trade_count`
- `datetime`, `date`
- `bar_return` — FORBIDDEN as feature (future data)
- `target` — FORBIDDEN as feature (future data)

### Cross-Market ETF Hourly Returns (9 assets)
- `tlt_return_1h` — Treasury bonds (flight to safety)
- `gld_return_1h` — Gold (fear/inflation)
- `xlk_return_1h` — Tech sector
- `xlf_return_1h` — Financial sector
- `qqq_return_1h` — Nasdaq 100 (tech-heavy, leads/diverges from SPY)
- `iwm_return_1h` — Russell 2000 small caps (risk appetite)
- `smh_return_1h` — Semiconductors (leads tech by hours)
- `hyg_return_1h` — High yield bonds (credit stress indicator)
- `xle_return_1h` — Energy sector (oil/inflation)

### S&P 500 Futures (ES) — overnight and pre-market
- `es_overnight` — ES return from previous 4PM to today 9AM
- `es_premarket` — ES return from midnight to 9AM
- `es_return_1h` — ES hourly return during market hours

### Intraday Volatility Proxy (UVXY)
- `uvxy_close` — UVXY price level
- `uvxy_return_1h` — UVXY hourly return (vol spike detection)
- `uvxy_return_4h` — UVXY 4-hour return

### 10-Year Treasury Yield (shifted 1 day)
- `tnx_yield` — yield level (previous day)
- `tnx_change` — daily yield change

### Daily VIX (shifted 1 day)
- `vix` — VIX close (previous day)
- `vix_term_structure` — VIX / VIX3M ratio (>1 = stressed)

### Overnight Sentiment (24/7 markets — shifted 1 day, no look-ahead)
- `btc_return` — Bitcoin daily return (crypto = global risk proxy)
- `btc_5d` — Bitcoin 5-day momentum
- `oil_return` — Crude oil daily return (inflation/geopolitical signal)
- `oil_5d` — Oil 5-day momentum
- `gold_fut_return` — Gold futures daily return (safe haven flow)
- `gold_fut_5d` — Gold 5-day momentum
- `usdjpy_return` — USD/JPY daily return (carry trade = risk appetite)
- `usdjpy_5d` — USD/JPY 5-day momentum

### Global Markets (previous day close — what world did before US open)
- `japan_return` — Japan (EWJ) previous day return
- `china_return` — China (FXI) previous day return
- `europe_return` — Germany (EWG) previous day return

### Bond Market Stress
- `move_level` — MOVE index level (bond volatility, like VIX for bonds)
- `move_change` — MOVE index daily change (spikes = stress)
- `yield_spread` — 30Y minus 5Y Treasury yield (curve steepness)
- `spread_change` — Daily change in yield spread

## What You Can Change in train.py

EVERYTHING. Be bold. Try radically different approaches:

- **Feature subsets** — start with 8-12 features, not 40+
- **Model type** — XGBoost, LightGBM, LogisticRegression, RandomForest, even simple rules
- **Hyperparameters** — try very different configs, not micro-tuning
- **Confidence threshold** — 0.05 to 0.50
- **Feature engineering** — derived signals, interactions, rolling stats
- **Entirely different strategies** — mean reversion vs momentum, time-of-day filters

## What You CANNOT Change

- prepare.py — data pipeline and evaluation
- Any file outside the intraday/ directory

## Iron Laws — NEVER VIOLATE

1. NEVER use `bar_return` or `target` as features (future data leak)
2. Only use data from PREVIOUS bars as features
3. Features must be computable from the available data columns
4. Keep model trainable in under 5 minutes
5. MUST average at least 1 trade per day
6. NEVER keep an experiment that scores below the all-time BEST_SCORE

## Experiment Strategy — CREATE NEW THINGS

CRITICAL: Do NOT just swap existing features or micro-tune C values.
After 3 failed swap/tune experiments, you MUST try one of these instead:

### 1. CREATE New Computed Features (highest priority)
Write new code in `compute_features()` to create features that don't exist yet:

```python
# Z-score: how unusual is today's gap vs recent history?
out["gap_zscore"] = (out["overnight_gap"] - out["overnight_gap"].rolling(20).mean()) / out["overnight_gap"].rolling(20).std()

# Momentum acceleration: is momentum speeding up or slowing down?
out["momentum_accel"] = out["return_1"] - out["return_1"].shift(1)

# Cross-market momentum agreement: how many ETFs agree on direction?
signs = np.column_stack([
    (out["qqq_return"].fillna(0) > 0).astype(int),
    (out["smh_return"].fillna(0) > 0).astype(int),
    (out["hyg_return"].fillna(0) > 0).astype(int),
    (out["tlt_return"].fillna(0) < 0).astype(int),  # TLT inverse
])
out["breadth_score"] = signs.sum(axis=1) / signs.shape[1]

# Volatility regime: is UVXY above its 20-bar average?
out["uvxy_regime"] = out["uvxy_spike"].rolling(20).mean()
out["uvxy_zscore"] = (out["uvxy_spike"] - out["uvxy_regime"]) / out["uvxy_spike"].rolling(20).std()

# Rolling correlation: are SPY and TLT moving together (stress) or apart (normal)?
out["spy_tlt_corr"] = out["return_1"].rolling(20).corr(out["tlt_return"])

# Time remaining: hours left to trade (scales the remaining-day return)
out["hours_remaining"] = 1.0 - out["time_of_day"]

# Cumulative daily return so far (is the day trending?)
out["day_trend"] = out["intraday_return"].fillna(0)

# Volume surge: is this bar's volume unusual vs today's average so far?
daily_avg_vol = out.groupby("date")["volume"].transform(lambda x: x.expanding().mean())
out["volume_surge"] = out["volume"] / daily_avg_vol.replace(0, 1)
```

### 2. Try Different Model Architectures
- **Ridge/Lasso regression** on raw features (sklearn Ridge, Lasso)
- **SVM** with RBF kernel (sklearn SVC with probability=True)
- **Stacking**: LogReg on top of XGBoost predictions + raw features
- **Rolling retrain**: train on last N bars only, not all history

### 3. Try Different Confidence Strategies
- **Calibrated confidence**: use `CalibratedClassifierCV` from sklearn
- **Variable threshold by time**: lower confidence in morning (more signal), higher in afternoon
- **Kelly criterion**: size positions by `edge * bankroll` instead of flat

### 4. Feature Interactions
Create interaction terms in `compute_features()`:
```python
out["gap_x_uvxy"] = out["overnight_gap"] * out["uvxy_spike"]  # gap behavior differs in high vol
out["momentum_x_breadth"] = out["return_1"] * out["breadth_score"]  # momentum confirmed by breadth
out["gap_x_time"] = out["overnight_gap"] * out["hours_remaining"]  # gap fill has time decay
```

### Key Rules
- After 3 failed experiments of the same type (swaps, tuning), SWITCH to a different type
- Every 5 experiments, try creating at least ONE new computed feature
- New features go in `compute_features()` AND `get_feature_columns()`
- Test one new feature at a time to isolate its effect
