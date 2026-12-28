"""The subspace test: how much depth survives if we keep only k directions?

W = U S V^T is the SVD of the trained probe. The rows of V^T are directions in feature space,
ordered by how strongly the probe uses them. For each k we keep part of every patch token,
send it through the SAME probe (never retrained) and measure delta1:

  top       only the first k directions
  random    k random directions instead (control)
  residual  everything except the first k directions (control)

At k = 0 "top" keeps nothing: the probe sees zeros and only its bias is left, so it predicts one
constant depth. That is the floor used in the recovery formula.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from .cache import CachedFeatures
from .config import output_dir
from .data import load_split
from .encoders import SPECS, layer_numbers
from .probe import ALL, LinearDepthProbe, layer_positions, load_probe

KINDS = ("top", "random", "residual")
METRICS = ("d1", "abs_rel", "rmse")


def svd_directions(weight: torch.Tensor) -> torch.Tensor:
    """Right singular vectors as columns, (D, 256), strongest first."""
    return torch.linalg.svd(weight.double(), full_matrices=False).Vh.T.to(weight.dtype)


def random_directions(dim: int, k: int, seed: int) -> torch.Tensor:
    """k random orthonormal directions, (dim, k)."""
    rng = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim, k, generator=rng)).Q


def intervened_weight(weight: torch.Tensor, directions: torch.Tensor, keep: bool) -> torch.Tensor:
    """Weights that act on full tokens exactly as W acts on projected tokens.

    Projecting the token z and then applying W is W (V V^T z) = (W V V^T) z, so we can project W
    once instead of projecting every token. keep=False gives "everything except".
    """
    projected = (weight @ directions) @ directions.T
    return projected if keep else weight - projected


@torch.inference_mode()
def evaluate(cfg: dict, probe: LinearDepthProbe, model: str, layer: str,
             weights: dict, device: str = "cuda") -> dict:
    """Test-set metrics for several weight variants, reading each cached feature only once.

    delta1 is computed per image and then averaged over images, as in Geosubprobe.
    """
    from evals.utils.metrics import evaluate_depth

    size, batch = cfg["data"]["image_size"], cfg["probe"]["batch_size"]
    features = CachedFeatures(cfg, model, "test", layer_positions(model, layer), device)
    depths = load_split(cfg, "test")[1]
    assert len(features) == len(depths), "Cache and dataset differ; run ensure_cache first."
    totals = {name: {m: 0.0 for m in METRICS} for name in weights}
    for start in range(0, len(features), batch):
        idx = np.arange(start, min(start + batch, len(features)))
        tokens = features[idx]
        target = torch.from_numpy(np.array(depths[idx]))[:, None].to(device)
        for name, weight in weights.items():
            result = evaluate_depth(probe(tokens, size, weight), target)  # one value per image
            for m in METRICS:
                totals[name][m] += float(result[m].sum())
    return {name: {m: v / len(features) for m, v in t.items()} for name, t in totals.items()}


def recovery(score: float, floor: float, full: float, min_gap: float) -> float:
    """(score at k - score at k=0) / (full score - score at k=0)."""
    return (score - floor) / (full - floor) if full - floor >= min_gap else float("nan")


def k95(ks: list[int], recoveries: list[float], target: float = 0.95) -> str:
    """Smallest k whose recovery reaches 95%, otherwise 'above 128'."""
    if any(np.isnan(r) for r in recoveries):
        return "not defined"
    return next((str(k) for k, r in zip(ks, recoveries) if r >= target), f"above {max(ks)}")


def subspace_test(cfg: dict, model: str, layer: str, seed: int, device: str = "cuda") -> list[dict]:
    """All k values, the top-k test and both controls, for one trained probe. Writes one CSV."""
    s = cfg["subspace"]
    probe = load_probe(cfg, model, layer, seed, device)
    W = probe.weight.detach()
    V = svd_directions(W)

    weights = {("full", ""): W}
    for k in s["ks"]:
        R = random_directions(W.shape[1], k, s["random_seed"] + k).to(W)
        weights["top", k] = intervened_weight(W, V[:, :k], keep=True)
        weights["random", k] = intervened_weight(W, R, keep=True)
        weights["residual", k] = intervened_weight(W, V[:, :k], keep=False)
    scores = evaluate(cfg, probe, model, layer, weights, device)

    full, floor = scores["full", ""]["d1"], scores["top", 0]["d1"]
    rows = []
    for (kind, k), m in scores.items():
        rows.append({"model": model, "layer": layer, "seed": seed, "kind": kind, "k": k,
                     "delta1": m["d1"], "abs_rel": m["abs_rel"], "rmse": m["rmse"],
                     "recovery": recovery(m["d1"], floor, full, s["min_gap"])})
    write_csv(output_dir(cfg) / "subspace" / f"{model}_{layer}_seed{seed}.csv", rows)

    top = [r["recovery"] for r in rows if r["kind"] == "top"]
    print(f"{model} {layer} seed {seed}: delta1 full {full:.4f}, k=0 {floor:.4f}, "
          f"k95 = {k95(s['ks'], top, s['recovery_target'])}")
    return rows


def layer_share(weight: torch.Tensor) -> list[float]:
    """Each layer's share (%) of the four-layer probe: Eq. 5 and Table 2 of Zhou et al.

    Summing S_m^2 * |v_m restricted to layer i|^2 over all directions m equals the sum of
    squared weights in layer i's block of W, which is what we compute.
    """
    squares = torch.stack([block.square().sum() for block in weight.chunk(4, dim=1)])
    return (100 * squares / squares.sum()).tolist()


def save_layer_share(cfg: dict, model: str, seed: int, device: str = "cuda") -> list[dict]:
    probe = load_probe(cfg, model, ALL, seed, device)
    share = layer_share(probe.weight.detach())
    rows = [{"model": model, "seed": seed, "layer": f"L{n}", "share_percent": s, "feature_rms": r}
            for n, s, r in zip(layer_numbers(model), share, probe.feature_rms)]
    write_csv(output_dir(cfg) / "layer_share" / f"{model}_seed{seed}.csv", rows)
    print(f"{SPECS[model]['label']} layer share: " + ", ".join(f"{r['layer']} {r['share_percent']:.1f}%" for r in rows))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
