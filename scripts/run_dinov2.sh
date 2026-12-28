#!/usr/bin/env bash
# The DINOv2 reproduction from the command line (same as notebook 01).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m depthdirs cache    --model dinov2
python -m depthdirs train    --model dinov2 --layer all4
python -m depthdirs subspace --model dinov2 --layer all4
