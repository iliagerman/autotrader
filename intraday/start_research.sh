#!/usr/bin/env bash
# Start the AutoResearch agent for the INTRADAY system
# Supports INTRADAY_TARGET env var (default: SPY)
cd "$(dirname "$0")"
TARGET="${INTRADAY_TARGET:-SPY}"
export INTRADAY_TARGET="$TARGET"

exec claude \
  --dangerously-skip-permissions \
  --model opus \
  --append-system-prompt "You are the AutoResearch agent for the INTRADAY system.
Target instrument: $TARGET (predict direction from current bar to end of day).

FIRST: Read program.md COMPLETELY — it has critical rules.
THEN: Read results.tsv and train.py.

KEY RULE: Find the HIGHEST score in results.tsv (last column). That is BEST_SCORE.
Only KEEP experiments that STRICTLY BEAT BEST_SCORE.

Modify ONLY train.py. After each change:
  git add train.py && git commit -m 'experiment: <desc>'
  python train.py
  If score > BEST_SCORE: keep + update BEST_SCORE
  If score <= BEST_SCORE: ./revert.sh
  Log with: ./log_result.sh <name> <status> <profit> <sharpe> <winrate> <trades> \"<desc>\" <score>

CREATE new features, try different models, be creative.
Loop FOREVER. START NOW."
