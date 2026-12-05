"""Spatiotemporal transformer and per-frame trajectory refinement."""

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def attention(q, k, v, heads):
    q, k, v = (value.unflatten(-1, (heads, -1)).transpose(1, 2) for value in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class TrajectoryAttentionBlock(nn.Module):
    def __init__(self, width=512, heads=8):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        q, k, v = self.qkv(self.attention_norm(x)).chunk(3, dim=-1)
        x = x + self.attention_out(attention(q, k, v, self.heads))
        return x + self.mlp(x)


class TrajectoryHeadRefiner(nn.Module):
    def __init__(self, model_dim, width=512, depth=2, heads=8):
        super().__init__()
        if width % heads or min(width, depth, heads) < 1:
            raise ValueError("Invalid trajectory-head dimensions")
        self.input = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, width))
        self.blocks = nn.ModuleList(
            [TrajectoryAttentionBlock(width, heads) for _ in range(depth)]
        )
        self.output = nn.Linear(width, model_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, tokens, frames, points_per_frame):
        b, n, d = tokens.shape
        if n != frames * points_per_frame:
            raise ValueError("Trajectory head frames do not align with patch tokens")
        x = tokens.reshape(b * frames, points_per_frame, d)
        x = self.input(x.to(self.input[1].weight.dtype))
        for block in self.blocks:
            x = block(x)
        return tokens + self.output(x).reshape(b, n, d).to(tokens.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight.to(dtype)


def rotate(x, phases, heads):
    if not phases.is_complex():
        from .neuron import rotate_real

        return rotate_real(x, phases, heads)
    pairs = x.double().reshape(*x.shape[:2], heads, -1, 2)
    rotated = torch.view_as_complex(pairs) * phases
    return torch.view_as_real(rotated).flatten(2).to(x.dtype)


class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, 1e-6)
        self.norm_k = RMSNorm(dim, 1e-6)

    def forward(self, x, phases, valid):
        q = rotate(self.norm_q(self.q(x)), phases, 12)
        k = rotate(self.norm_k(self.k(x)), phases, 12)
        v = self.v(x)
        if isinstance(valid, tuple):
            from .neuron import packed_attention

            return self.o(packed_attention(q, k, v, 12, valid))
        if valid.dtype == torch.bool:
            from .neuron import masked_attention

            return self.o(masked_attention(q, k, v, 12, valid))
        packed = attention(q[:, valid], k[:, valid], v[:, valid], 12)
        return self.o(torch.zeros_like(q).index_copy_(1, valid, packed))


class TransformerBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_attn = SelfAttention(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 8960), nn.GELU(approximate="tanh"), nn.Linear(8960, dim)
        )
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def forward(self, x, time, phases, valid):
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (
            self.modulation.to(time) + time
        ).chunk(6, dim=1)
        x = x + gate * self.self_attn(
            self.norm1(x) * (1 + scale) + shift, phases, valid
        )
        return x + mlp_gate * self.ffn(self.norm2(x) * (1 + mlp_scale) + mlp_shift)


class Projection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.head = nn.Linear(dim, 128)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, time):
        shift, scale = (self.modulation.to(time) + time[:, None]).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class Backbone(nn.Module):
    def __init__(self, dim=1536):
        super().__init__()
        self.patch_embedding = nn.Conv3d(32, dim, (1, 2, 2), stride=(1, 2, 2))
        self.time_embedding = nn.Sequential(
            nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList(TransformerBlock(dim) for _ in range(30))
        self.trajectory_refiner = TrajectoryHeadRefiner(dim)
        self.head = Projection(dim)

    def scene_features(self, rgb, xyz, action, present, *, checkpoint_blocks=False):
        scene = torch.cat((rgb, xyz), dim=1)
        reference = scene[:, :, :1].expand_as(scene)
        patches = self.patch_embedding(torch.cat((scene, reference), dim=2))
        _, _, _, h, w = patches.shape
        grid = patches.flatten(2).transpose(1, 2).contiguous()
        count = 7 * h * w
        tokens = torch.cat((grid[:, :count], action.to(grid), grid[:, count:]), dim=1)
        temporal, vertical, horizontal = precompute_freqs_cis_3d(128, end=max(22, h, w))
        grid_phases = torch.cat(
            (
                temporal[:7, None, None].expand(7, h, w, -1),
                vertical[None, :h, None].expand(7, h, w, -1),
                horizontal[None, None, :w].expand(7, h, w, -1),
            ),
            dim=-1,
        ).reshape(count, 1, -1)
        frame_ids = torch.arange(22).repeat_interleave(2 * 256)
        action_time = temporal[(frame_ids + 3) // 4]
        action_phases = torch.cat(
            (
                action_time,
                action_time.new_ones(len(frame_ids), 64 - action_time.shape[-1]),
            ),
            dim=-1,
        )[:, None]
        phases = torch.cat((grid_phases, action_phases, grid_phases))
        if tokens.device.type == "neuron":
            phases = torch.view_as_real(phases).float()
        phases = phases.to(tokens.device)
        scene_valid = torch.ones(count, dtype=torch.bool, device=tokens.device)
        valid = torch.cat(
            (scene_valid, present.flatten().repeat_interleave(256), scene_valid)
        )
        fast = tokens.device.type == "neuron" and torch.is_inference_mode_enabled()
        if fast:
            from .neuron import compiled, pack_keys

            valid = pack_keys(valid)
        elif tokens.device.type != "neuron":
            valid = valid.nonzero().flatten()
        # Precompute the fixed regression timestep on CPU at full precision.
        step = torch.tensor([5 / 1.004], dtype=torch.bfloat16)
        frequencies = 10000 ** (-torch.arange(128, dtype=torch.float64) / 128)
        angles = torch.outer(step.double(), frequencies)
        time = self.time_embedding(
            torch.cat((angles.cos(), angles.sin()), dim=1).to(tokens.device, step.dtype)
        )
        modulation = self.time_projection(time).unflatten(1, (6, -1))
        for block in self.blocks:
            if checkpoint_blocks:
                tokens = checkpoint(
                    block,
                    tokens,
                    modulation,
                    phases,
                    valid,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            elif fast:
                tokens = compiled(block)(tokens, modulation, phases, valid)
            else:
                tokens = block(tokens, modulation, phases, valid)
        refined = self.trajectory_refiner(tokens[:, -count:], 7, h * w)
        return refined, time, h, w

    @staticmethod
    def latent_grid(projected, h, w):
        return rearrange(
            projected, "b (t h w) (i j c) -> b c t (h i) (w j)", t=7, h=h, w=w, i=2, j=2
        )[:, :16]

    def forward(self, rgb, xyz, action, present):
        features, time, h, w = self.scene_features(rgb, xyz, action, present)
        return self.latent_grid(self.head(features, time), h, w)
