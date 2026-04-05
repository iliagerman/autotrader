# AutoTrader — Autonomous SPY Options Day Trading System

An autonomous day trading system that uses machine learning to predict SPY (S&P 500 ETF) direction and trade options accordingly. Built on the [Karpathy AutoResearch](https://github.com/karpathy/AutoResearch) framework — an AI agent continuously experiments with features, models, and hyperparameters, keeping only changes that improve cross-validated performance.

> **DISCLAIMER: This is an experimental research project. It is NOT financial advice. The authors take NO responsibility for any financial losses incurred by using this software. Trading options involves substantial risk of loss and is not suitable for all investors. Use at your own risk. Past performance (simulated or otherwise) does not guarantee future results.**

## How It Works

The system has two independent trading strategies:

### Daily Bot (SPY Options, 1 trade/day)

Every trading day at **10:00 AM ET**, the bot:

1. **Retrains** a LightGBM model on ~10 years of SPY + VIX + alternative data (~1 second)
2. **Fetches** today's morning features (overnight gap, first 30min range, VIX level, volume)
3. **Predicts** whether SPY will go UP or DOWN between 10AM and 3PM
4. If confident enough, **buys** an ATM SPY call (bullish) or put (bearish)
5. Falls back to SPXL/SPXS leveraged ETFs if the options order fails
6. At **3:00 PM ET**, closes all positions and logs P&L

The model trades selectively (~1 time per week). It can optionally re-evaluate every hour (10AM-2PM) and enter on the first confident signal.

### Intraday Bot (Multi-Asset, Hourly Bars)

A more experimental system trading on **1-hour bars** across SPY (or QQQ):

1. Uses cross-market signals from 9 ETFs (bonds, gold, sectors, semiconductors)
2. Incorporates S&P 500 futures, VIX proxy (UVXY), treasury yields, and overnight sentiment
3. Trades multiple times per day with XGBoost predictions
4. Same risk constraints and end-of-day close rules

## Dashboard Screenshots

### Daily Strategy
![Daily Dashboard](docs/dashboard_daily.png)

### Intraday Strategy
![Intraday Dashboard](docs/dashboard_intraday.png)

## Architecture

```
autotrader/
├── bot/
│   ├── trader.py              # Daily paper trading bot (SPY options)
│   └── intraday_trader.py     # Intraday paper trading bot
├── daily/                     # Daily strategy (primary)
│   ├── prepare.py             # IMMUTABLE: data pipeline + 5-fold walk-forward CV
│   ├── train.py               # AGENT-EDITABLE: model, features, hyperparameters
│   ├── program.md             # Research directions for the AI agent
│   ├── start_research.sh      # Launch autonomous research loop
│   └── results.tsv            # Experiment history
├── intraday/                  # Intraday strategy (experimental)
│   ├── prepare.py             # IMMUTABLE: hourly data pipeline + CV
│   ├── train.py               # AGENT-EDITABLE: model + features
│   ├── program.md             # Research directions
│   └── start_research.sh      # Launch autonomous research loop
├── config/
│   ├── settings.py            # API keys (from .env), training params
│   └── iron_laws.py           # Hard risk constraints (never loosened)
├── evaluation/
│   ├── backtester.py          # Options P&L simulation (Black-Scholes approx)
│   ├── metrics.py             # Sharpe, drawdown, win rate, IC
│   ├── cv.py                  # Cross-validation orchestration
│   └── enrichment.py          # Alternative data loading
├── clients/
│   └── alpaca_client.py       # Alpaca API client for data + trading
├── web_dashboard.py           # Flask web dashboard
├── dashboard.py               # Terminal dashboard
├── justfile                   # Command runner (like Make)
└── requirements.txt           # Python dependencies
```

## Quick Start

### Prerequisites

- Python 3.9+
- [just](https://github.com/casey/just) command runner (`brew install just` on macOS)
- An [Alpaca](https://alpaca.markets/) paper trading account (free)

### 1. Clone and install

```bash
git clone git@github.com:iliagerman/autotrader.git
cd autotrader
just setup
```

This creates a virtual environment and installs all dependencies.

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your Alpaca API credentials:

```env
# Daily trading bot
ALPACA_API_KEY=your_api_key_here
ALPACA_SECRET_KEY=your_secret_key_here

# Intraday trading bot (separate account recommended)
INTRA_ALPACA_API_KEY=your_intraday_api_key_here
INTRA_ALPACA_SECRET_KEY=your_intraday_secret_key_here

# Paper trading (default)
ALPACA_ENVIRONMENT=paper
```

Get your keys from [Alpaca Dashboard](https://app.alpaca.markets/) -> Paper Trading -> API Keys.

### 3. Train the model

```bash
# Train daily model (runs 5-fold walk-forward CV)
just train

# Train intraday model
just train-intraday
```

### 4. Run the trading bot

```bash
# Single trading session (today only)
just trade

# Continuous mode (runs every trading day automatically)
just trade-continuous

# Test mode (predictions only, no real trades, works anytime)
just trade-test
```

### 5. Monitor

```bash
# Web dashboard at http://localhost:5050
just dashboard

# Terminal dashboard
just dashboard-terminal

# Check account equity and open positions
just status
```

## All Commands

| Command | Description |
|---|---|
| `just setup` | Create virtual environment and install dependencies |
| `just train` | Train daily model once (5-fold CV evaluation) |
| `just train-intraday` | Train intraday model once |
| `just trade` | Run one trading session (today) |
| `just trade-continuous` | Run every trading day at 10 AM ET |
| `just trade-test` | Test predictions without placing trades |
| `just close` | Emergency: close all open positions |
| `just status` | Check account equity and positions |
| `just dashboard` | Web dashboard (http://localhost:5050) |
| `just dashboard-terminal` | Terminal dashboard |
| `just research` | Start autonomous daily model improvement loop |
| `just research-intraday` | Start autonomous intraday model improvement loop |
| `just results` | Show daily experiment history |
| `just results-intraday` | Show intraday experiment history |
| `just reset` | Clear daily cache and results |
| `just reset-intraday` | Clear intraday cache and results |

## AutoResearch Loop

The system uses [Karpathy's AutoResearch](https://github.com/karpathy/AutoResearch) ratchet pattern:

1. AI agent reads `program.md` (research directions)
2. Modifies `train.py` (features, model, hyperparameters)
3. Runs 5-fold walk-forward cross-validation
4. **If score improved** -> keeps the change
5. **If score worsened** -> reverts via git
6. Repeats indefinitely

Only `train.py` is editable. `prepare.py` (data pipeline + CV framework) is immutable.

```bash
# Start daily research loop
just research

# Start intraday research loop
just research-intraday
```

## Risk Constraints (Iron Laws)

Hard limits enforced at code level — the AI agent cannot loosen these:

| Constraint | Value | Purpose |
|---|---|---|
| Max position size | 12% of bankroll | Limit single-trade risk |
| Max position dollars | $2,400 | Hard cap per trade |
| Max total deployed | 36% of bankroll | Never all-in |
| Stop loss | -50% of option value | Cut losses |
| Take profit | +100% of option value | Lock in gains |
| No trades before | 10:00 AM ET | Skip noisy open |
| Close all by | 3:30 PM ET | No overnight positions |
| Max trades/day | 3 | Prevent overtrading |
| Max daily loss | -5% of bankroll | Circuit breaker |
| Min confidence | 10% | Only trade when model is confident |
| Skip FOMC days | Yes | Avoid binary event risk |

## Key Design Decisions

- **Walk-forward CV**: 5 rolling time windows prevent overfitting to a single period
- **Look-ahead bias prevention**: All features use shifted data (previous day's VIX, etc.)
- **Options P&L simulation**: Simplified Black-Scholes approximation — expect 30-50% less profit in live trading vs simulation
- **Paper trading only by default**: Set `ALPACA_ENVIRONMENT=paper` to avoid real money risk
- **No overnight positions**: Everything closes by 3:30 PM ET

## Data Sources

All data is fetched via [yfinance](https://github.com/ranaroussi/yfinance) (free, no API key needed):

- **SPY**: Daily OHLCV with pre-market, 10AM open, and 3PM close prices
- **VIX**: Volatility index (shifted 1 day to avoid look-ahead)
- **Alternative data**: BTC, gold, oil, USD/JPY, Japan/China/Europe ETFs, bond indices

Trading execution uses the [Alpaca API](https://alpaca.markets/) (free paper trading account required).

---

> **DISCLAIMER: This project is provided "as-is" for educational and research purposes only. It is NOT financial advice. The authors take NO responsibility for any financial losses. Trading involves substantial risk. Do not trade with money you cannot afford to lose. Simulated results do not guarantee future performance. Always consult a qualified financial advisor before making investment decisions.**
