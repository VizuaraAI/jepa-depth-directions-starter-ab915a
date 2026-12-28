"""The four frozen encoders behind one interface.

encoder(images) takes ImageNet-normalised images (B,3,480,480) and returns patch tokens
(B, 4, N, D): the output of the block at 1/4, 1/2, 3/4 and the end of the network.
No CLS token and no final LayerNorm, for any model.

Three details matter here; see docs/protocol.md for the full story:
  * MAE: Geosubprobe's wrapper reads one block early (it indexes a list whose first entry is
    the patch embedding). We read the same relative depth for all four models.
  * V-JEPA 2: positions are computed from config.crop_size, not from the input. At 480 px the
    default of 256 would give wrong positions without any error, so we set it when loading.
  * V-JEPA 2 is a video model: a single image is repeated to fill one two-frame tubelet.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SPECS = {
    "dinov2": dict(label="DINOv2 ViT-L/14", patch=14, dim=1024, depth=24, objective="match a teacher"),
    "mae": dict(label="MAE ViT-L/16", patch=16, dim=1024, depth=24, objective="reconstruct pixels",
                checkpoint="facebook/vit-mae-large"),
    "ijepa": dict(label="I-JEPA ViT-H/14", patch=14, dim=1280, depth=32, objective="predict latents (images)",
                  checkpoint="facebook/ijepa_vith14_1k"),
    "vjepa2": dict(label="V-JEPA 2 ViT-L", patch=16, dim=1024, depth=24, objective="predict latents (video)",
                   checkpoint="facebook/vjepa2-vitl-fpc64-256"),
}


def layer_numbers(model: str) -> list[int]:
    """Blocks we read, counted from 1: [6, 12, 18, 24] for ViT-L, [8, 16, 24, 32] for ViT-H."""
    depth = SPECS[model]["depth"]
    return [depth // 4, depth // 2, depth * 3 // 4, depth]


def grid_size(model: str, image_size: int) -> int:
    """Patches per side after padding: 35 for patch size 14, 30 for patch size 16 (at 480 px)."""
    patch = SPECS[model]["patch"]
    return -(-image_size // patch)


def pad_to_patch(images: torch.Tensor, patch: int) -> torch.Tensor:
    """Zero-pad evenly to a multiple of the patch size (480 becomes 490 for patch size 14)."""
    pad_h, pad_w = (-images.shape[-2]) % patch, (-images.shape[-1]) % patch
    return F.pad(images, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))


def sincos_positions(dim: int, grid: int) -> torch.Tensor:
    """MAE's fixed 2D sine-cosine positions for a grid x grid image, shape (grid*grid, dim)."""
    omega = 1.0 / 10000 ** (np.arange(dim // 4, dtype=np.float64) / (dim // 4))
    rows, cols = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")

    def encode(pos):
        angles = np.outer(pos.reshape(-1), omega)
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)

    return torch.from_numpy(np.concatenate([encode(cols), encode(rows)], axis=1)).float()


def transformer_blocks(module: nn.Module, depth: int) -> nn.ModuleList:
    """Find the list of transformer blocks; its attribute name changed between transformers versions."""
    found = [m for m in module.modules() if isinstance(m, nn.ModuleList) and len(m) == depth]
    if len(found) != 1:
        raise RuntimeError(f"Expected one list of {depth} blocks, found {len(found)}")
    return found[0]


class FrozenEncoder(nn.Module):
    """Shared part: pad, run the network, collect four block outputs, keep patch tokens only."""

    def __init__(self, model: str, image_size: int = 480):
        super().__init__()
        self.spec = SPECS[model]
        self.layers = layer_numbers(model)
        self.grid = grid_size(model, image_size)
        self.net = self.load(image_size).eval().float().requires_grad_(False)
        self._captured: list[torch.Tensor] = []
        blocks = transformer_blocks(self.net, self.spec["depth"])
        for number in self.layers:
            blocks[number - 1].register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        self._captured.append(output[0] if isinstance(output, (tuple, list)) else output)

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self._captured = []
        self.run(pad_to_patch(images, self.spec["patch"]))
        n_patches = self.grid ** 2
        # Patch tokens are always the last ones, so this drops CLS where a model has it.
        tokens = torch.stack([x[:, -n_patches:] for x in self._captured], dim=1)
        self._captured = []
        assert tokens.shape[1:] == (4, n_patches, self.spec["dim"]), tokens.shape
        return tokens

    def load(self, image_size: int) -> nn.Module:
        raise NotImplementedError

    def run(self, images: torch.Tensor) -> None:
        raise NotImplementedError


class DINOv2(FrozenEncoder):
    def load(self, image_size):
        # Same source and weights as Geosubprobe (evals/models/dino.py).
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", trust_repo=True)

    def run(self, images):
        self.net.forward_features(images)


class MAE(FrozenEncoder):
    def load(self, image_size):
        from transformers import ViTMAEModel

        net = ViTMAEModel.from_pretrained(self.spec["checkpoint"])
        # As in Geosubprobe: recompute MAE's fixed positions for the larger grid.
        self.register_buffer("positions", sincos_positions(self.spec["dim"], self.grid)[None])
        return net

    def run(self, images):
        # The library's forward pass always masks and shuffles patches, so we do the steps by hand.
        emb = self.net.embeddings
        x = emb.patch_embeddings.projection(images).flatten(2).transpose(1, 2) + self.positions
        x = torch.cat([emb.cls_token.expand(len(x), -1, -1), x], dim=1)  # CLS has a zero position
        for block in transformer_blocks(self.net, self.spec["depth"]):
            out = block(x)
            x = out[0] if isinstance(out, (tuple, list)) else out


class IJEPA(FrozenEncoder):
    def load(self, image_size):
        from transformers import IJepaModel

        return IJepaModel.from_pretrained(self.spec["checkpoint"])

    def run(self, images):
        self.net(pixel_values=images, interpolate_pos_encoding=True)


class VJEPA2(FrozenEncoder):
    def load(self, image_size):
        from transformers import VJEPA2Model

        # crop_size drives the rotary positions; it must match the input (see the module docstring).
        crop = self.grid * self.spec["patch"]
        return VJEPA2Model.from_pretrained(self.spec["checkpoint"], crop_size=crop).encoder

    def run(self, images):
        clip = images[:, None].repeat(1, 2, 1, 1, 1)  # (B, 2 frames, 3, H, W): one tubelet
        self.net(pixel_values_videos=clip)


CLASSES = {"dinov2": DINOv2, "mae": MAE, "ijepa": IJEPA, "vjepa2": VJEPA2}


def load_encoder(model: str, image_size: int = 480, device: str = "cuda") -> FrozenEncoder:
    if model != "dinov2":
        import transformers

        transformers.logging.set_verbosity_error()  # hides a long, harmless list of unused decoder weights
    return CLASSES[model](model, image_size).to(device).eval()
