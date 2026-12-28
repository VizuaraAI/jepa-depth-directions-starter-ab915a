"""Run each frozen encoder once and keep its patch tokens on disk (fp16).

Layout:  <root>/cache/<model>/<split>/chunk_000.npy   shape (images, 4 layers, N patches, D)

`ensure_cache` is safe to call at any time. For every chunk it uses the first of these that works:
  1. the file on the session disk,
  2. the copy on Google Drive (when mirroring is on and the chunk fitted in the budget),
  3. extracting the chunk again from the images.
So a session that ends half way costs at most one chunk.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .config import drive_is_mounted
from .data import SPLITS, load_split, normalise
from .encoders import SPECS, grid_size, layer_numbers, load_encoder

GB = 1e9


def bytes_per_image(model: str, image_size: int = 480) -> int:
    return 4 * grid_size(model, image_size) ** 2 * SPECS[model]["dim"] * 2


def print_cache_sizes(image_size: int = 480) -> None:
    print(f"{'model':18s} {'train (795)':>12s} {'test (654)':>12s} {'total':>10s}")
    for model, spec in SPECS.items():
        size = bytes_per_image(model, image_size) / GB
        print(f"{spec['label']:18s} {795 * size:9.1f} GB {654 * size:9.1f} GB {1449 * size:7.1f} GB")


def cache_dir(root: Path, model: str, split: str) -> Path:
    return root / "cache" / model / split


def _signature(cfg: dict, model: str, split: str, n_images: int) -> dict:
    """Everything that would make an old cache wrong if it changed."""
    size = cfg["data"]["image_size"]
    return {"model": model, "split": split, "n_images": n_images, "image_size": size,
            "layers": layer_numbers(model), "grid": grid_size(model, size),
            "dim": SPECS[model]["dim"], "chunk_images": cfg["cache"]["chunk_images"]}


def _open_dir(path: Path, signature: dict) -> Path:
    """Create the folder, or check that an existing one was made with the same settings."""
    path.mkdir(parents=True, exist_ok=True)
    meta = path / "meta.json"
    if meta.exists() and json.loads(meta.read_text()) != signature:
        raise RuntimeError(f"{path} was cached with different settings. Delete that folder and run again.")
    meta.write_text(json.dumps(signature))
    return path


def _copy(src: Path, dst: Path) -> None:
    """Copy under a temporary name first, so an interrupted copy never looks finished."""
    part = dst.with_suffix(".part")
    shutil.copyfile(src, part)
    part.replace(dst)


def _drive_cache_bytes(cfg: dict) -> int:
    return sum(f.stat().st_size for f in (cfg["paths"]["drive"] / "cache").glob("*/*/*.npy"))


def ensure_cache(cfg: dict, model: str, device: str = "cuda", splits: tuple = SPLITS) -> None:
    """Make sure every chunk of this model is on the session disk.

    Training probes only needs splits=("train",); the subspace test only needs ("test",).
    """
    size = cfg["data"]["image_size"]
    use_drive = (cfg["cache"]["mirror_to_drive"] and drive_is_mounted(cfg)
                 and cfg["paths"]["drive"] != cfg["paths"]["local"])
    encoder = None
    not_mirrored = 0

    for split in splits:
        images, _ = load_split(cfg, split)
        step = cfg["cache"]["chunk_images"]
        sig = _signature(cfg, model, split, len(images))
        local = _open_dir(cache_dir(cfg["paths"]["local"], model, split), sig)
        drive = _open_dir(cache_dir(cfg["paths"]["drive"], model, split), sig) if use_drive else None

        for c, start in enumerate(range(0, len(images), step)):
            batch = images[start:start + step]
            name = f"chunk_{c:03d}.npy"
            expected = len(batch) * bytes_per_image(model, size)  # .npy adds a 128-byte header
            if _is_complete(local / name, expected):
                continue
            if drive and _is_complete(drive / name, expected):
                _copy(drive / name, local / name)
                print(f"{model}/{split}/{name}: restored from Drive")
                continue

            if encoder is None:
                need = 1.05 * bytes_per_image(model, size) * 1449
                free = shutil.disk_usage(cfg["paths"]["local"]).free
                if free < need:
                    print(f"WARNING: {free / GB:.0f} GB free on the session disk, a full cache of "
                          f"{model} needs {need / GB:.0f} GB. Delete another model's cache first.")
                encoder = load_encoder(model, size, device)
            began = time.time()
            tokens = extract(encoder, batch, cfg["cache"]["batch_size"], device)
            part = local / "chunk.part.npy"
            np.save(part, tokens)
            part.replace(local / name)
            rate = len(batch) / (time.time() - began)

            where = "session disk"
            if drive:
                if _drive_cache_bytes(cfg) + expected <= cfg["cache"]["drive_budget_gb"] * GB:
                    try:
                        _copy(local / name, drive / name)
                        where = "session disk + Drive"
                    except OSError as err:  # Drive full or disconnected: the local copy is enough
                        print(f"Could not write to Drive ({err}); keeping the local copy only.")
                        drive = None
                else:
                    not_mirrored += 1
            print(f"{model}/{split}/{name}: extracted {len(batch)} images "
                  f"({rate:.1f} images/s) -> {where}")

    if not_mirrored:
        print(f"{not_mirrored} chunks stayed on the session disk because the Drive budget is used up. "
              "In a new session they are simply extracted again.")
    print(f"{model}: {' and '.join(splits)} cache ready")


def _is_complete(path: Path, expected_bytes: int) -> bool:
    return path.exists() and path.stat().st_size >= expected_bytes


def extract(encoder, images: np.ndarray, batch_size: int, device: str) -> np.ndarray:
    out = []
    for start in range(0, len(images), batch_size):
        tokens = encoder(normalise(images[start:start + batch_size]).to(device)).half()
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("A feature value does not fit in fp16.")
        out.append(tokens.cpu().numpy())
    return np.concatenate(out)


def clear_cache(cfg: dict, model: str, where: str = "drive") -> None:
    """Delete one model's cached features ("drive" or "local"). Probes and results are kept."""
    path = cfg["paths"][where] / "cache" / model
    if path.exists():
        shutil.rmtree(path)
        print(f"Deleted {path}")
    if where == "drive":
        print("Google Drive keeps deleted files in the Trash, and they still use your quota: empty it.")


class CachedFeatures:
    """Read tokens for any set of images: `features[[3, 7, 9]]` gives (3, N, D * n_layers)."""

    def __init__(self, cfg: dict, model: str, split: str, layers: list[int], device: str = "cuda"):
        """layers: positions 0 to 3 (quarter, half, three quarters, end). All four are concatenated."""
        root = cache_dir(cfg["paths"]["local"], model, split)
        self.layers, self.device = layers, device
        self.chunk = cfg["cache"]["chunk_images"]
        self.files = [np.load(f, mmap_mode="r") for f in sorted(root.glob("chunk_[0-9]*.npy"))]
        self.n = sum(len(f) for f in self.files)
        self.on_device = None

    def __len__(self) -> int:
        return self.n

    def preload(self) -> None:
        """Keep the whole split on the GPU when it fits; training then takes seconds per epoch."""
        if not str(self.device).startswith("cuda"):
            return
        shape = self.files[0].shape
        need = self.n * len(self.layers) * shape[2] * shape[3] * 2
        free, _ = torch.cuda.mem_get_info()
        if need < 0.6 * free:
            self.on_device = torch.cat([torch.from_numpy(f[:, self.layers]).to(self.device) for f in self.files])

    def __getitem__(self, indices) -> torch.Tensor:
        if self.on_device is not None:
            x = self.on_device[torch.as_tensor(indices, device=self.device)]
        else:
            rows = [self.files[i // self.chunk][i % self.chunk][self.layers] for i in map(int, indices)]
            x = torch.from_numpy(np.stack(rows)).to(self.device)
        b, l, n, d = x.shape
        return x.float().permute(0, 2, 1, 3).reshape(b, n, l * d)


def feature_scale(cfg: dict, model: str) -> list[float]:
    """Root-mean-square token value of each of the four layers (first chunk of the training split).

    Useful when reading the layer-share table: a layer with large values needs smaller probe
    weights to have the same effect, which lowers its share.
    """
    root = cache_dir(cfg["paths"]["local"], model, "train")
    x = np.load(root / "chunk_000.npy", mmap_mode="r")
    return [float(np.sqrt(np.mean(np.square(x[:, l], dtype=np.float64)))) for l in range(4)]
