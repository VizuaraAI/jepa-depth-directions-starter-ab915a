"""Fast checks on random data: no downloads, no GPU. Run: python -m pytest -q tests

They need Geosubprobe (GEOSUBPROBE_DIR, or /content/Geosubprobe after the setup notebook).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from depthdirs import encoders, subspace  # noqa: E402
from depthdirs.cache import bytes_per_image  # noqa: E402
from depthdirs.config import load_config  # noqa: E402
from depthdirs.probe import LinearDepthProbe  # noqa: E402

cfg = load_config()
GRID, DIM = 6, 300


@pytest.fixture
def setup():
    torch.manual_seed(0)
    probe = LinearDepthProbe(cfg, DIM, GRID).eval()
    return probe, torch.randn(2, GRID * GRID, DIM)


def as_map(tokens):
    return tokens.transpose(1, 2).unflatten(2, (GRID, GRID))


def original_forward(probe, feature_map, size=48):
    """Geosubprobe's own order of operations: enlarge features first, then the linear layer."""
    return torch.nn.functional.interpolate(probe.inner(feature_map), size=(size, size), mode="bilinear", align_corners=True)


def test_fast_probe_equals_geosubprobe(setup):
    probe, tokens = setup
    assert torch.allclose(probe(tokens, 48), original_forward(probe, as_map(tokens)), atol=1e-4)


@pytest.mark.parametrize("k", [0, 1, 8, 128])
def test_projecting_weights_equals_projecting_tokens(setup, k):
    probe, tokens = setup
    W = probe.weight.detach()
    V = subspace.svd_directions(W)[:, :k]
    projected = tokens @ V @ V.T
    top = probe(tokens, 48, subspace.intervened_weight(W, V, keep=True))
    rest = probe(tokens, 48, subspace.intervened_weight(W, V, keep=False))
    assert torch.allclose(top, original_forward(probe, as_map(projected)), atol=1e-3)
    assert torch.allclose(rest, original_forward(probe, as_map(tokens - projected)), atol=1e-3)


def test_k0_is_one_constant_depth_and_all_directions_is_full(setup):
    probe, tokens = setup
    W = probe.weight.detach()
    V = subspace.svd_directions(W)
    floor = probe(tokens, 48, subspace.intervened_weight(W, V[:, :0], keep=True))
    assert floor.std() < 1e-5
    full = probe(tokens, 48, subspace.intervened_weight(W, V, keep=True))
    assert torch.allclose(full, probe(tokens, 48), atol=1e-3)


def test_layer_share_equals_equation_5():
    W = torch.randn(256, 4 * 300)
    _, S, Vh = torch.linalg.svd(W, full_matrices=False)
    energy = torch.stack([(S[:, None] ** 2 * v ** 2).sum() for v in Vh.chunk(4, dim=1)])
    assert np.allclose(subspace.layer_share(W), (100 * energy / energy.sum()).numpy(), atol=1e-2)


def test_random_directions_are_orthonormal_and_repeatable():
    R = subspace.random_directions(300, 16, seed=1)
    assert torch.allclose(R.T @ R, torch.eye(16), atol=1e-5)
    assert torch.equal(R, subspace.random_directions(300, 16, seed=1))
    assert subspace.random_directions(300, 0, seed=1).shape == (300, 0)


def test_k95_rule():
    ks = [0, 1, 2, 4]
    assert subspace.k95(ks, [0, 0.5, 0.95, 1.0]) == "2"
    assert subspace.k95(ks, [0, 0.1, 0.2, 0.3]) == "above 4"
    assert subspace.k95(ks, [float("nan")] * 4) == "not defined"
    assert subspace.recovery(0.6, 0.2, 0.6, 0.01) == 1


def test_layers_and_grid():
    assert encoders.layer_numbers("dinov2") == [6, 12, 18, 24]
    assert encoders.layer_numbers("ijepa") == [8, 16, 24, 32]
    assert encoders.grid_size("ijepa", 480) == 35 and encoders.grid_size("vjepa2", 480) == 30
    assert bytes_per_image("dinov2") == 4 * 35 * 35 * 1024 * 2
