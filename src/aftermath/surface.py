"""Spatially anchored surface tokens for the two action slots."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class XYZFeatures(nn.Module):
    def __init__(self, width, bands=8):
        super().__init__()
        self.bands = bands
        self.net = nn.Sequential(
            nn.Linear(3 * (1 + 2 * bands), width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, xyz):
        frequencies = math.pi * 2 ** torch.arange(
            self.bands, dtype=torch.float32, device=xyz.device
        )
        phase = xyz.float().unsqueeze(-1) * frequencies
        encoded = torch.cat(
            [xyz.float(), phase.sin().flatten(-2), phase.cos().flatten(-2)], -1
        )
        return self.net(encoded)


class SpatialResampleBlock(nn.Module):
    def __init__(self, width=256, heads=8):
        super().__init__()
        self.heads = heads
        self.query_norm = nn.LayerNorm(width)
        self.source_norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, queries, source):
        b, m, d = queries.shape
        n = source.shape[1]
        h = self.heads
        q = self.q(self.query_norm(queries)).reshape(b, m, h, d // h).transpose(1, 2)
        normed = self.source_norm(source)
        k = self.k(normed).reshape(b, n, h, d // h).transpose(1, 2)
        v = self.v(normed).reshape(b, n, h, d // h).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, m, d)
        queries = queries + self.out(mixed)
        return queries + self.ffn(queries)


class SurfaceAdapter(nn.Module):
    """Encode a time-aligned pair of articulated surfaces."""

    def __init__(self, model_dim=1536, width=256):
        super().__init__()
        self.content = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, width))
        self.local_position = XYZFeatures(width)
        self.resampler = nn.ModuleList(SpatialResampleBlock(width) for _ in range(3))
        self.projection = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, model_dim)
        )
        self.scene_position = XYZFeatures(model_dim)
        self.placement = nn.Sequential(
            nn.Linear(4, model_dim), nn.SiLU(), nn.Linear(model_dim, model_dim)
        )
        self.frame_embedding = nn.Embedding(22, model_dim)
        self.hand_embedding = nn.Embedding(2, model_dim)
        self.modality = nn.Parameter(torch.empty(model_dim))

    def forward(self, features, anchors, centers, scales, hierarchy, present):
        # One clip at a time. Encode only the occupied frame/slot pairs.
        fixed = present.device.type == "neuron"
        if fixed:
            rows = torch.arange(44, device=present.device)
            frames, slots = rows // 2, rows % 2
        else:
            frames, slots = present.nonzero(as_tuple=True)
        tokens = self.modality.new_zeros(22, 2, 256, self.modality.numel())
        if not frames.numel() and self.training and torch.is_grad_enabled():
            # Participate in distributed gradient reduction even for clips with no visible action.
            tokens = tokens + sum(p.flatten()[:1].sum() * 0 for p in self.parameters())
        if frames.numel():
            xyz = anchors[frames, slots].float()
            center = centers[frames, slots].float()
            scale = scales[frames, slots].float()
            local = (xyz - center[:, None]) / scale[:, None]
            source = self.content(
                features[frames, slots].float()
            ) + self.local_position(local)
            indices = hierarchy[frames, slots].long()
            if fixed:
                indices = torch.where(present.flatten()[:, None], indices, 0)
            query = source.gather(
                1, indices[..., None].expand(-1, -1, source.shape[-1])
            )
            query = self.resampler[0](query, source)
            query = self.resampler[1](query[:, :512], query)
            query = self.resampler[2](query[:, :256], query)
            position = xyz.gather(1, indices[:, :256, None].expand(-1, -1, 3))
            encoded = self.projection(query) + self.scene_position(position)
            placement = self.placement(torch.cat((center, scale.log()), dim=-1))
            encoded = (
                encoded + placement[:, None] + self.frame_embedding(frames)[:, None]
            )
            occupied = encoded + self.hand_embedding(slots)[:, None] + self.modality
            if fixed:
                return (occupied * present.flatten()[:, None, None]).reshape(
                    1, -1, occupied.shape[-1]
                )
            tokens[frames, slots] = occupied.to(tokens.dtype)
        return tokens.reshape(1, -1, tokens.shape[-1])
