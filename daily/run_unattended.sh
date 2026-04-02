#!/usr/bin/env expect -f
# Launches the DAILY research agent unattended.

set timeout 120

cd [file dirname [info script]]

spawn claude --dangerously-skip-permissions --model opus \
  --append-system-prompt "You are the AutoResearch agent for the DAILY system. IMMEDIATELY read program.md, results.tsv, and train.py in this directory, then begin experimenting. Modify ONLY train.py. USE_OPTIONS must stay True. PRIMARY GOAL: reduce max_drawdown below 10% while keeping profit high. After each change: git add train.py && git commit -m 'experiment: <desc>' then run python train.py. If score improved, keep. If worse, run ./revert.sh. Log to results.tsv. Loop FOREVER. START NOW."

# Wait for claude to be ready
sleep 15

# Send "start" followed by enter
send "start\r"

# Let it run forever
set timeout -1
expect eof
