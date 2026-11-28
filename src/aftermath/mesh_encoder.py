"""TripoSG posterior-mean encoder for articulated surface points and normals."""

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def farthest_points(xyz, count):
    """Greedy farthest-point sampling with index zero as the first anchor."""
    points = xyz.float()
    selected = torch.empty(count, device=points.device, dtype=torch.long)
    distance = points.new_full((len(points),), float("inf"))
    index = selected.new_zeros(1)
    for step in range(count):
        selected[step] = index[0]
        delta = points - points.index_select(0, index)
        distance = torch.minimum(distance, delta.square().sum(dim=1))
        index = distance.argmax().reshape(1)
    return selected


class FloatLayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(x.dtype)


class SurfaceAttention(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.to_q = nn.Linear(512, 512, bias=False)
        self.to_k = nn.Linear(512, 512, bias=False)
        self.to_v = nn.Linear(512, 512, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(512, 512)])
        self.cross = cross
        self.norm_cross = nn.LayerNorm(512) if cross else nn.Identity()

    def forward(self, x, context):
        source = self.norm_cross(context)
        q, k, v = self.to_q(x), self.to_k(source), self.to_v(source)
        # TripoSG stores the projections interleaved by head, including for self-attention.
        if self.cross:
            q = q.unflatten(-1, (8, 64))
            k, v = torch.cat((k, v), dim=-1).unflatten(-1, (8, 128)).chunk(2, dim=-1)
        else:
            q, k, v = (
                torch.cat((q, k, v), dim=-1).unflatten(-1, (8, 192)).chunk(3, dim=-1)
            )
        mixed = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.to_out[0](mixed.transpose(1, 2).flatten(2))


class ShapeBlock(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        if cross:
            self.norm2 = FloatLayerNorm(512)
            self.attn2 = SurfaceAttention(True)
        else:
            self.norm1 = FloatLayerNorm(512)
            self.attn1 = SurfaceAttention(False)
        self.norm3 = FloatLayerNorm(512)
        self.expand = nn.Linear(512, 2048)
        self.contract = nn.Linear(2048, 512)

    def forward(self, x, context):
        if self.cross:
            x = x + self.attn2(self.norm2(x), context)
        else:
            normed = self.norm1(x)
            x = x + self.attn1(normed, normed)
        return x + self.contract(F.gelu(self.expand(self.norm3(x))))


class MeshEncoder(nn.Module):
    """Encode a hand or robot mesh in its local bounding box."""

    def __init__(self):
        super().__init__()
        self.proj_in = nn.Linear(54, 512)
        self.blocks = nn.ModuleList(ShapeBlock(i == 0) for i in range(9))
        self.norm_out = nn.LayerNorm(512)
        self.quant = nn.Linear(512, 128)

    @classmethod
    def from_pretrained(cls, weights=None, device="cuda"):
        if str(device).split(":")[0] == "neuron":
            from .neuron import device_for_rank

            device_for_rank()
        weights = weights or hf_hub_download(
            "VAST-AI/TripoSG",
            "vae/diffusion_pytorch_model.safetensors",
            revision="2c1c516d22d58db486a058d98d31bb6177344e06",
        )
        with torch.device("meta"):
            model = cls()
        with safe_open(str(weights), framework="pt", device="cpu") as archive:
            state = {}
            for name in model.state_dict():
                key = name if name.startswith("quant.") else "encoder." + name
                key = key.replace(".expand.", ".ff.net.0.proj.").replace(
                    ".contract.", ".ff.net.2."
                )
                state[name] = archive.get_tensor(key).to(
                    device=device,
                    dtype=torch.bfloat16
                    if str(device).startswith("neuron")
                    else torch.float16,
                )
            model.load_state_dict(state, assign=True)
        return model.requires_grad_(False).eval()

    @torch.inference_mode()
    def encode(self, points, normals):
        device = self.quant.weight.device
        xyz = torch.as_tensor(points, device=device, dtype=self.quant.weight.dtype)
        normals = torch.as_tensor(normals, device=device, dtype=self.quant.weight.dtype)
        # Select anchors from unquantized geometry on the host for the BF16 backend.
        geometry = (
            torch.as_tensor(points, dtype=torch.float32)
            if device.type == "neuron"
            else xyz
        )
        if len(points) == 2048:
            indices = torch.arange(2048, device=geometry.device)
        else:
            candidates = np.random.default_rng(7).choice(
                len(points), 8192, replace=False
            )
            subset = geometry[candidates]
            indices = torch.as_tensor(candidates, device=geometry.device)[
                farthest_points(subset, 2048)
            ]
        anchors = geometry[indices]
        indices = indices.to(device)
        bands = 2 ** torch.arange(8, dtype=xyz.dtype, device=device)
        angles = (xyz[..., None] * bands).flatten(1)
        features = torch.cat((xyz, angles.sin(), angles.cos(), normals), dim=1)[None]
        with torch.autocast(device.type, dtype=self.quant.weight.dtype):
            context = self.proj_in(features)
            x = self.proj_in(features[:, indices])
            for block in self.blocks:
                x = block(x, context)
            means = self.quant(self.norm_out(x))[0, :, :64]
        seeds = farthest_points(anchors, 256)
        if seeds.unique().numel() != 256 or not torch.isfinite(means).all():
            raise ValueError(
                "Surface encoding requires finite geometry with at least 256 distinct anchors"
            )
        return (
            means.to(torch.float16).cpu().numpy(),
            anchors.float().cpu().numpy(),
            seeds.short().cpu().numpy(),
        )
