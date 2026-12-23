#!/bin/sh
# Rebuild every result, table and chart. CPU only.
set -e
cd "$(dirname "$0")"
[ -f data/demand.csv ] || python src/data.py
python src/checks.py
python src/train.py tune
python src/train.py final
python src/train.py noise
python src/evaluate.py
python src/shift.py
python src/tuning_seeds.py
python src/diagnostics.py truncation
python src/diagnostics.py cost
python src/diagnostics.py tuning
python src/chapter.py
