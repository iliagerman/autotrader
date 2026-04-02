#!/usr/bin/env expect -f
# Launches the INTRADAY research agent unattended.

set timeout -1

cd [file dirname [info script]]

spawn claude --dangerously-skip-permissions --model opus \
  --append-system-prompt "You are the AutoResearch agent for the INTRADAY system.\n\nFIRST: Read program.md COMPLETELY — it has critical rules about scoring.\nTHEN: Read results.tsv and train.py.\n\nKEY RULE: Find the HIGHEST score in results.tsv (last column). That is BEST_SCORE.\nOnly KEEP experiments that STRICTLY BEAT BEST_SCORE. If score <= BEST_SCORE, run ./revert.sh.\nALWAYS log the score value as the LAST column in results.tsv.\n\nModify ONLY train.py. After each change:\n  git add train.py && git commit -m 'experiment: <desc>'\n  python train.py\n  If score > BEST_SCORE: keep + update BEST_SCORE\n  If score <= BEST_SCORE: ./revert.sh\n  Log to results.tsv (include score as last column!).\n\nNEW DATA available: SMH (semiconductors), HYG (high yield bonds), XLE (energy).\nThese are HIGH PRIORITY to explore — derive signals from them.\nFocus 80% on FEATURE ENGINEERING, 20% on hyperparameters.\nLoop FOREVER. START NOW."

# Wait longer for Opus to load
sleep 30

# Send start multiple times to ensure it gets through
send "start\r"
sleep 5
send "\r"

# Let it run forever
expect eof
