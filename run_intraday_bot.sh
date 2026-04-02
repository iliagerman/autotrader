#!/usr/bin/env bash
cd ~/auto_day_trader
source .venv/bin/activate
exec python -m bot.intraday_trader --continuous
