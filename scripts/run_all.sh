#!/usr/bin/env bash
# The main run: four models, five probes each, one seed, then tables and plots.
# Steps that are already done are skipped, so after a disconnect just run it again.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for model in dinov2 mae ijepa vjepa2; do
  python -m depthdirs train    --model "$model"
  python -m depthdirs subspace --model "$model"
done
python -m depthdirs report
