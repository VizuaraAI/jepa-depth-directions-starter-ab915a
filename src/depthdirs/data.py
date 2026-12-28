"""NYU Depth V2 labeled set: 795 training and 654 test images.

Input is nyuv2_snorm_all.pkl, built by Geosubprobe's data_processing/create_nyu_pkl.py.
We never touch the GeoNet training zips or Geosubprobe's NYU_geonet loader.

`prepare` crops everything to 480x480 once and writes four .npy files (about 2.3 GB).
After that the pkl is not needed any more.
"""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch

from .config import data_dir, drive_data_dir, drive_is_mounted

SPLITS = ("train", "test")
EXPECTED = {"train": 795, "test": 654}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prepare(cfg: dict, pkl_path: str | Path) -> Path:
    """Turn the pkl into small, memory-mappable arrays, on session disk and on Drive."""
    out = data_dir(cfg)
    if is_ready(out):
        print(f"Already prepared: {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {pkl_path} (this needs several GB of RAM) ...")
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)  # only open a pkl you built yourself

    size = cfg["data"]["image_size"]
    height, width = raw["images"].shape[-2:]
    top, left = (height - size) // 2, (width - size) // 2  # 0 and 80 for 480x640
    crop = (slice(None), slice(top, top + size), slice(left, left + size))

    counts = {}
    for split in SPLITS:
        idx = np.asarray(raw[f"{split}_indices"]).astype(int)
        counts[split] = len(idx)
        if len(idx) != EXPECTED[split]:
            print(f"WARNING: {split} has {len(idx)} images, the standard split has {EXPECTED[split]}")
        images = np.stack([raw["images"][i][crop] for i in idx]).astype(np.uint8)
        depths = np.stack([raw["depths"][i][crop[1:]] for i in idx]).astype(np.float32)
        depths[~np.isfinite(depths) | (depths > cfg["data"]["max_depth"])] = 0  # 0 means "no depth here"
        np.save(out / f"{split}_images.npy", images)
        np.save(out / f"{split}_depths.npy", depths)
        print(f"{split}: {len(idx)} images, {100 * (depths > 0).mean():.1f}% of pixels have a depth")
    if set(map(int, raw["train_indices"])) & set(map(int, raw["test_indices"])):
        raise ValueError("Train and test indices overlap; rebuild the pkl.")
    (out / "meta.json").write_text(json.dumps({"size": size, "counts": counts}))

    if drive_is_mounted(cfg) and drive_data_dir(cfg) != out:
        shutil.copytree(out, drive_data_dir(cfg), dirs_exist_ok=True)
        print(f"Copied to {drive_data_dir(cfg)}. You can now delete the pkl from Drive if it is there.")
    return out


def is_ready(path: Path) -> bool:
    # meta.json is written last, so its presence means the arrays are complete
    return (path / "meta.json").exists()


def ensure_data(cfg: dict) -> Path:
    """Copy the prepared arrays from Drive to the session disk if this is a new session."""
    local, drive = data_dir(cfg), drive_data_dir(cfg)
    if not is_ready(local):
        if not is_ready(drive):
            raise FileNotFoundError("NYU arrays not found. Run notebooks/00_setup.ipynb first.")
        print("New session: copying NYU arrays from Drive ...")
        shutil.copytree(drive, local, dirs_exist_ok=True)
    return local


def load_split(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Images (N,3,480,480) uint8 and depths (N,480,480) float32 in metres, memory-mapped."""
    root = ensure_data(cfg)
    limit = cfg["data"][f"limit_{split}"]
    images = np.load(root / f"{split}_images.npy", mmap_mode="r")[:limit]
    depths = np.load(root / f"{split}_depths.npy", mmap_mode="r")[:limit]
    return images, depths


def normalise(images_uint8: np.ndarray) -> torch.Tensor:
    """ImageNet normalisation, used when all four models were trained.

    Note: the I-JEPA preprocessor file on the Hugging Face Hub says mean 0.5 and std 0.5, but
    Meta's own I-JEPA training code uses the ImageNet values, so we follow the training code.
    """
    x = torch.from_numpy(np.array(images_uint8)).float() / 255
    return (x - IMAGENET_MEAN) / IMAGENET_STD
