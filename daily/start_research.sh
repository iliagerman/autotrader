#!/usr/bin/env bash
# Start the AutoResearch agent for the DAILY system
cd "$(dirname "$0")"
exec claude \
  --dangerously-skip-permissions \
  --model opus \
  --append-system-prompt "You are the AutoResearch agent for the DAILY system.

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

NEVER change USE_OPTIONS — it MUST stay True.
NEVER use future data as features (close_3pm, target, actual_return, high_after_entry, low_after_entry).
New data available: btc_return, oil_return, gold_fut_return, usdjpy_return, japan_return, china_return, europe_return, move_level, move_change, yield_spread, spread_change.
Loop FOREVER. START NOW."
