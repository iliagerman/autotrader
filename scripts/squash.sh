#!/usr/bin/env bash
# Squash all commits into a single commit.
# Usage: ./scripts/squash.sh
#        ./scripts/squash.sh "Custom commit message"
set -e

MSG="${1:-Auto day trader — SPY intraday 1-hour prediction system}"
ROOT=$(git rev-list --max-parents=0 HEAD)

git reset --soft "$ROOT"
git commit --amend -m "$MSG"
echo "Squashed to single commit: $(git rev-parse --short HEAD)"
