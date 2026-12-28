#!/usr/bin/env bash
# Install everything on a fresh Colab session (Python 3.13). Safe to run again.
# Geosubprobe's own requirements.txt is deliberately NOT used: its pins have no Python 3.13 builds.
set -euo pipefail

GEOSUB="${GEOSUBPROBE_DIR:-/content/Geosubprobe}"
COMMIT=b2425a7   # the version this kit was tested with

if [ ! -d "$GEOSUB/.git" ]; then
  git clone --quiet https://github.com/Zhou-Weichen/Geosubprobe.git "$GEOSUB"
fi
git -C "$GEOSUB" checkout --quiet "$COMMIT"

python -m pip install --quiet loguru einops mat73 pytest "transformers>=4.53"
# The notebooks also add this folder to the Python path, so a failed editable install is not a problem.
python -m pip install --quiet -e "$GEOSUB" >/tmp/geosubprobe_install.log 2>&1 \
  || echo "Note: editable install of Geosubprobe failed (see /tmp/geosubprobe_install.log); continuing"

python - <<'PY'
import sys, torch, transformers
print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE: choose Runtime > Change runtime type > L4 GPU")
PY
echo "Setup finished"
