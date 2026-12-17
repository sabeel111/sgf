#!/usr/bin/env bash
cd "$(dirname "$0")"
.venv/bin/python niah.py --n 20 --tag niah --methods sgf_orbital > results/niah_orbital_run.log 2>&1
.venv/bin/python field_eval.py --n 5 > results/field_eval_run.log 2>&1
