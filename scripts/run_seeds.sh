#!/usr/bin/env bash
# January: repeat seeds, four-layer probe only.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for model in dinov2 mae ijepa vjepa2; do
  python -m depthdirs train    --model "$model" --layer all4 --seed 9 --seed 10
  python -m depthdirs subspace --model "$model" --layer all4 --seed 9 --seed 10
done
python -m depthdirs report
