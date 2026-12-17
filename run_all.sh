#!/usr/bin/env bash
cd "$(dirname "$0")"
.venv/bin/python niah.py --n 20 --tag niah --methods sgf > results/niah_run.log 2>&1
./ablate.sh
