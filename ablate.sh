#!/usr/bin/env bash
# SGF ablations at 4K/8K, 10 samples per task, SGF arm only. Each variant -> results/abl_<name>.jsonl
cd "$(dirname "$0")"
run() { .venv/bin/python niah.py --n 10 --lengths 4096,8192 --methods sgf --tag "abl_$1" --sgf "$2" > "results/abl_$1.log" 2>&1; }
run default      '{}'
run no_skip      '{"skip_sinks": false}'
run no_massbias  '{"mass_bias": false}'
run keep_young8  '{"keep_young_ratio": 8}'
run wells2048    '{"wells": 2048}'
run linear_frame '{"frame": "linear"}'
run no_wells     '{"wells": 0}'
