# AutoResearch Program — SPY Daily Options Trading

You are an autonomous ML research agent. Your job is to improve the trading
strategy in `train.py` by modifying it and measuring the result.

## What You're Building

A model that predicts whether SPY will go UP or DOWN from 10:00 AM to 3:00 PM,
then trades SPY options (calls for bullish, puts for bearish) on that prediction.
Options provide leverage but have theta decay — the model must be selective.

## The Experiment Loop — FOLLOW EXACTLY

### Step 1: Establish the best score
Read results.tsv. Find the HIGHEST score (last column). That is BEST_SCORE.

### Step 2: Make ONE change to train.py
Commit it:
```
git add train.py && git commit -m 'experiment: <desc>'
```

### Step 3: Run and evaluate
```
python train.py 2>&1
```

### Step 4: Keep or revert
**If score > BEST_SCORE:** keep, update BEST_SCORE
**If score <= BEST_SCORE:** run `./revert.sh`

### Step 5: Log and loop
```
./log_result.sh <name> <status> <profit> <sharpe> <winrate> <trades> "<desc>" <score>
```
LOOP FOREVER.

## Scoring

Score = profit * win_rate_bonus - drawdown_cost + Sharpe_bonus
- Higher profit = higher score
- Higher win rate = bonus multiplier on profit
- Drawdown subtracts proportionally (not a cliff)
- Trade count does NOT affect score

## Available Data Columns

prepare.py provides daily bars with these columns:
- `date`, `open_930`, `open_10am`, `close_3pm`, `high`, `low`, `volume`, `volume_ratio`
- `first_30min_range`, `first_30min_direction`, `gap`, `vix`
- `high_after_entry`, `low_after_entry` — FORBIDDEN as features (future data)
- `close_3pm`, `target`, `actual_return` — FORBIDDEN as features (future data)

### NEW Alternative Data (shifted 1 day, no look-ahead)
These are available but likely NOT yet used in train.py — try them!

**Overnight sentiment (24/7 markets):**
- `btc_return`, `btc_5d` — Bitcoin (global risk proxy, crypto crash = stocks drop)
- `oil_return`, `oil_5d` — Crude oil (inflation/geopolitical signal)
- `gold_fut_return`, `gold_fut_5d` — Gold futures (safe haven flow)
- `usdjpy_return`, `usdjpy_5d` — USD/JPY (carry trade = risk appetite)

**Global markets (what the world did before US open):**
- `japan_return` — Japan/Asia session sentiment
- `china_return` — China risk factor
- `europe_return` — European session

**Bond market stress:**
- `move_level`, `move_change` — MOVE index (bond volatility, spikes = equity drops)
- `yield_spread`, `spread_change` — 30Y-5Y yield curve (steepness = growth signal)

## What You Can Change in train.py

EVERYTHING. Be bold:
- **Feature engineering** — create new computed features, not just toggle existing ones
- **Model type** — XGBoost, LightGBM, LogisticRegression, RandomForest, ensembles
- **Hyperparameters** — try radically different configs
- **Confidence threshold**
- USE_OPTIONS MUST stay True (we trade SPY options)

## Iron Laws — NEVER VIOLATE

1. NEVER use close_3pm, target, actual_return, high_after_entry, low_after_entry as features
2. USE_OPTIONS MUST stay True
3. Keep model trainable in under 5 minutes

## Experiment Strategy — CREATE NEW THINGS

After 3 failed incremental tweaks, SWITCH to something different:

### CREATE New Computed Features
```python
# Z-score: how unusual is today's gap vs recent history?
out["gap_zscore"] = (out["gap"] - out["gap"].rolling(20).mean()) / out["gap"].rolling(20).std()

# Global risk composite: overnight markets agree on direction?
out["global_risk"] = (out["btc_return"] + out["oil_return"] + out["japan_return"] + out["europe_return"]) / 4

# Bond stress signal: MOVE spiking while yields flatten = bad
out["bond_stress"] = out["move_change"] * -out["spread_change"]

# Multi-day momentum: is SPY trending or mean-reverting?
out["momentum_5d"] = out["prev_day_return"] + out["prev_2day_return"] + out.get("prev_3day_return", 0)
```

### Try Different Model Architectures
- Stacking: LogReg on top of tree model predictions
- Voting: 3 different models, majority rules
- Ridge regression on z-scored features

### Try Different Strategies
- Only trade on days when global markets agree (japan + europe same direction)
- Only trade gap fills (gap > 0.3% and model predicts reversal)
- VIX regime: different model for VIX > 20 vs VIX < 20

### Key Rules
- After 3 failed tweaks of the same type, PIVOT to something completely different
- Every 5 experiments, try at least ONE new computed feature
- The new alternative data (BTC, oil, global markets) is HIGH PRIORITY — explore it
