#!/usr/bin/env bash
# Only needed if nyuv2_snorm_all.pkl is gone. Follows Geosubprobe's data_processing/README.md,
# without the GeoNet training zips (61 GB + 70 GB), which this project does not use.
# Downloads about 3.8 GB to the session disk.
set -euo pipefail

GEOSUB="${GEOSUBPROBE_DIR:-/content/Geosubprobe}"
mkdir -p "$GEOSUB/data/nyuv2"
cd "$GEOSUB/data/nyuv2"
wget -c -q --show-progress https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
wget -c -q --show-progress https://dl.fbaipublicfiles.com/fair_self_supervision_benchmark/nyuv2_surfacenormal_metadata.zip
unzip -q -o nyuv2_surfacenormal_metadata.zip
mv -f surfacenormal_metadata/* .
cd "$GEOSUB/data_processing"
python create_nyu_pkl.py
ls -lh "$GEOSUB/data/nyuv2/nyuv2_snorm_all.pkl"
