"""Load the YAML config and work out where files live."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ENV = {"geosubprobe": "GEOSUBPROBE_DIR", "local": "DEPTHDIRS_LOCAL", "drive": "DEPTHDIRS_DRIVE"}


def load_config(path: str | Path = REPO / "configs" / "default.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for key, var in ENV.items():
        cfg["paths"][key] = Path(os.environ.get(var, cfg["paths"][key]))

    # The probe, loss and metric come from Geosubprobe itself, so make it importable.
    # (A fresh `pip install -e` is not visible to an already running notebook kernel.)
    geosub = str(cfg["paths"]["geosubprobe"])
    if geosub not in sys.path:
        sys.path.insert(0, geosub)
    return cfg


def data_dir(cfg: dict) -> Path:
    return cfg["paths"]["local"] / "nyu480"


def drive_data_dir(cfg: dict) -> Path:
    return cfg["paths"]["drive"] / "nyu480"


def output_dir(cfg: dict) -> Path:
    """Probe checkpoints and result CSVs. Small, so they always go straight to Drive."""
    path = cfg["paths"]["drive"] / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def drive_is_mounted(cfg: dict) -> bool:
    drive = cfg["paths"]["drive"]
    if str(drive).startswith("/content/drive"):
        return Path("/content/drive/MyDrive").exists()
    return True
