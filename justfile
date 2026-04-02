# AutoResearch SPY Trading System

# ── Daily System (1 trade/day, options) ──

# Research loop for daily model
research:
    daily/start_research.sh

# Web dashboard — open http://localhost:5050 in your browser
dashboard:
    source .venv/bin/activate && python web_dashboard.py

# Terminal dashboard (alternative)
dashboard-terminal:
    source .venv/bin/activate && python dashboard.py

# Run paper trading bot (single day)
trade:
    source .venv/bin/activate && python -m bot.trader

# Run paper trading bot (continuous, every trading day)
trade-continuous:
    source .venv/bin/activate && python -m bot.trader --continuous

# Test trade (place immediately, ignore market hours)
trade-test:
    source .venv/bin/activate && python -m bot.trader --test

# Close all open positions
close:
    source .venv/bin/activate && python -c "from alpaca.trading.client import TradingClient; from config.settings import ALPACA; c = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True); c.cancel_orders(); [c.close_position(p.symbol) for p in c.get_all_positions()]; print('All positions closed.')"

# Check current account + positions
status:
    source .venv/bin/activate && python -c "\
    from alpaca.trading.client import TradingClient; \
    from config.settings import ALPACA; \
    c = TradingClient(ALPACA.api_key, ALPACA.secret_key, paper=True); \
    a = c.get_account(); \
    print(f'Equity: \${float(a.equity):,.2f}  Cash: \${float(a.cash):,.2f}'); \
    positions = c.get_all_positions(); \
    [print(f'  {p.symbol} qty={p.qty} P&L=\${float(p.unrealized_pl):,.2f}') for p in positions] if positions else print('  No open positions')"

# Show daily experiment results
results:
    @cat daily/results.tsv | column -t -s $'\t'

# Train daily model once and show output
train:
    source .venv/bin/activate && python daily/train.py

# ── Intraday System ──

# Research loop for intraday model (SPY by default)
research-intraday target="SPY":
    cd intraday && INTRADAY_TARGET={{target}} ./start_research.sh

# Train intraday model once
train-intraday target="SPY":
    source .venv/bin/activate && cd intraday && INTRADAY_TARGET={{target}} python train.py

# Show intraday experiment results
results-intraday:
    @cat intraday/results.tsv | column -t -s $'\t'

# Reset intraday experiments
reset-intraday:
    @echo "experiment\tstatus\tnet_profit\tsharpe\twin_rate\tnum_trades\tdescription\ttimestamp" > intraday/results.tsv
    @rm -f data/cache/intraday_data.pkl
    @echo "Intraday results and cache cleared."

# ── Maintenance ──

# Squash all commits into one
squash:
    ./scripts/squash.sh

# ── Setup ──

# Install dependencies
setup:
    python -m venv .venv
    source .venv/bin/activate && pip install -r requirements.txt

# Reset daily experiments
reset:
    @echo "experiment\tstatus\tnet_profit\tsharpe\twin_rate\tnum_trades\tdescription\ttimestamp" > daily/results.tsv
    @rm -f data/cache/prepared_data.pkl data/cache/trained_model.pkl
    @echo "Daily results and cache cleared."
