"""Geosubprobe's linear depth probe, trained on cached patch tokens.

The probe is one linear layer from a patch token to 256 scores, one per depth bin. The predicted
depth is the average of the bin depths, weighted by those scores. Weights, loss, metric and
learning-rate schedule are Geosubprobe's own code; this file only feeds them cached tokens.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .cache import CachedFeatures, feature_scale
from .config import output_dir
from .data import load_split
from .encoders import SPECS, grid_size, layer_numbers

ALL = "all4"


def layer_names(model: str) -> list[str]:
    """Four single-layer probes plus the four-layer probe, e.g. ['L6','L12','L18','L24','all4']."""
    return [f"L{n}" for n in layer_numbers(model)] + [ALL]


def layer_positions(model: str, layer: str) -> list[int]:
    return [0, 1, 2, 3] if layer == ALL else [layer_names(model).index(layer)]


class LinearDepthProbe(nn.Module):
    def __init__(self, cfg: dict, feat_dim: int, grid: int):
        super().__init__()
        from evals.models.probes import DepthHead  # Geosubprobe

        p = cfg["probe"]
        self.grid = grid
        self.inner = DepthHead(feat_dim, head_type="linear", prediction_type="bindepth",
                               min_depth=p["min_depth"], max_depth=cfg["data"]["max_depth"], kernel_size=1)
        assert self.inner.head.conv.out_channels == p["n_bins"]

    @property
    def weight(self) -> torch.Tensor:
        """W, shape (256 bins, feature size). Its SVD gives the depth directions."""
        return self.inner.head.conv.weight.flatten(1)

    def forward(self, tokens: torch.Tensor, out_size: int, weight: torch.Tensor | None = None) -> torch.Tensor:
        """tokens (B, N, D) to depth (B, 1, out_size, out_size).

        Geosubprobe enlarges the features 4x and then applies the linear layer. Doing the linear
        layer first gives the same numbers (both steps are linear) with far less memory.
        """
        weight = self.weight if weight is None else weight
        scores = F.linear(tokens, weight, self.inner.head.conv.bias)
        scores = scores.transpose(1, 2).unflatten(2, (self.grid, self.grid))
        scores = F.interpolate(scores, scale_factor=4, mode="bilinear", align_corners=True)
        depth = self.inner.predict(scores)
        return F.interpolate(depth, size=(out_size, out_size), mode="bilinear", align_corners=True)


def probe_path(cfg: dict, model: str, layer: str, seed: int) -> Path:
    path = output_dir(cfg) / "probes" / model
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{layer}_seed{seed}.pth"


def recipe(cfg: dict) -> dict:
    """The settings a trained probe depends on. Stored with it, so an old probe is never reused by mistake."""
    return {"probe": cfg["probe"], "data": cfg["data"]}


def train_probe(cfg: dict, model: str, layer: str, seed: int, device: str = "cuda") -> Path:
    from evals.utils.losses import DepthLoss
    from evals.utils.optim import cosine_decay_linear_warmup

    path = probe_path(cfg, model, layer, seed)
    if path.exists():
        if torch.load(path, map_location="cpu", weights_only=True)["recipe"] != recipe(cfg):
            raise RuntimeError(f"{path} was trained with other settings. Delete or move it, then run again.")
        print(f"{model} {layer} seed {seed}: already trained")
        return path

    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    p, size = cfg["probe"], cfg["data"]["image_size"]
    features = CachedFeatures(cfg, model, "train", layer_positions(model, layer), device)
    features.preload()
    depths = load_split(cfg, "train")[1]
    assert len(features) == len(depths), "Cache and dataset differ; run ensure_cache first."

    probe = LinearDepthProbe(cfg, SPECS[model]["dim"] * len(features.layers), grid_size(model, size)).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=p["lr"])
    steps = -(-len(features) // p["batch_size"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: cosine_decay_linear_warmup(s, p["epochs"] * steps, p["warmup_epochs"] * steps))
    loss_fn = DepthLoss(max_depth=cfg["data"]["max_depth"])

    began, losses = time.time(), []
    for epoch in range(p["epochs"]):
        total = 0.0
        for idx in np.array_split(order_rng.permutation(len(features)), steps):
            target = torch.from_numpy(np.array(depths[np.sort(idx)]))[:, None].to(device)
            loss = loss_fn(probe(features[np.sort(idx)], size), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        losses.append(total / steps)
    print(f"{model} {layer} seed {seed}: loss {losses[0]:.3f} -> {losses[-1]:.3f} "
          f"in {time.time() - began:.0f} s")

    torch.save({"probe": probe.inner.state_dict(), "losses": losses, "recipe": recipe(cfg),
                "feature_rms": feature_scale(cfg, model), "model": model, "layer": layer, "seed": seed}, path)
    return path


def load_probe(cfg: dict, model: str, layer: str, seed: int, device: str = "cuda") -> LinearDepthProbe:
    path = probe_path(cfg, model, layer, seed)
    if not path.exists():
        raise FileNotFoundError(f"No trained probe at {path}. Run notebooks/03_train_probes.ipynb first.")
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["recipe"] != recipe(cfg):
        raise RuntimeError("This probe was trained with other settings than the current config.")
    dim = SPECS[model]["dim"] * len(layer_positions(model, layer))
    probe = LinearDepthProbe(cfg, dim, grid_size(model, cfg["data"]["image_size"])).to(device)
    probe.inner.load_state_dict(saved["probe"])
    probe.feature_rms = saved["feature_rms"]  # token size per layer, for the layer-share table
    return probe.eval()
