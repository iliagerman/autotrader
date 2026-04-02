#!/usr/bin/env bash
# Log an experiment result to results.tsv safely.
# Usage: ./log_result.sh <experiment> <status> <net_profit> <sharpe> <win_rate> <num_trades> <description> <score>
set -e

EXPERIMENT="$1"
STATUS="$2"
NET_PROFIT="$3"
SHARPE="$4"
WIN_RATE="$5"
NUM_TRADES="$6"
DESCRIPTION="$7"
SCORE="$8"
TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$EXPERIMENT" "$STATUS" "$NET_PROFIT" "$SHARPE" "$WIN_RATE" "$NUM_TRADES" \
    "$DESCRIPTION" "$TIMESTAMP" "$SCORE" >> results.tsv
