#!/usr/bin/env bash
# Revert only train.py to the previous commit's version.
# Does NOT touch other files (evaluation/cv.py, prepare.py, etc.)
git checkout HEAD~1 -- train.py
git commit -m "revert: undo last experiment"
