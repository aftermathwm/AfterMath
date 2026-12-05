"""Causal observation encoders and displacement decoder adapted from Wan2.1."""

import itertools

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

CACHE_T = 2


def cat_frames(tensors):
    """Concatenate along time. On Neuron, stack the frames instead, which is exact and avoids a slow
    concatenation along a non-leading dimension."""
    if tensors[0].device.type != "neuron":
        return torch.cat(tensors, dim=2)
    dtype = tensors[0].dtype
    for t in tensors[1:]:
        dtype = torch.promote_types(dtype, t.dtype)
    return torch.stack([f for t in tensors for f in t.to(dtype).unbind(2)], dim=2)


class CausalConv3d(nn.Conv3d):
    """
    Causal 3D convolution.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = cat_frames([cache_x, x])
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)

        return super().forward(x)


class _ChannelRMSNorm(torch.autograd.Function):
    """x / max(||x||, eps) * scale over channels, saving only x and the inverse norm for backward."""

    @staticmethod
    def forward(ctx, x, scale):
        wide = torch.promote_types(x.dtype, torch.float32)
        inverse = x.to(wide).square().sum(1, keepdim=True).clamp_min(1e-24).rsqrt()
        ctx.save_for_backward(x, inverse, scale)
        return (x.to(wide) * inverse * scale).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, inverse, scale = ctx.saved_tensors
        wide = inverse.dtype
        values, grad = x.to(wide), grad.to(wide)
        scaled = grad * scale
        dot = (scaled * values).sum(1, keepdim=True)
        dx = inverse * scaled - values * inverse.pow(3) * dot
        dims = [i for i in range(values.dim()) if i != 1]
        dscale = (grad * values * inverse).sum(dims).reshape(scale.shape)
        return dx.to(x.dtype), dscale.to(scale.dtype)


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        if x.device.type == "neuron" and self.channel_first and torch.is_grad_enabled():
            return _ChannelRMSNorm.apply(x, self.gamma * self.scale) + self.bias
        return (
            F.normalize(x, dim=(1 if self.channel_first else -1))
            * self.scale
            * self.gamma
            + self.bias
        )


class Upsample(nn.Upsample):
    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        if self.training and x.device.type == "neuron":
            # These decoder layers double each spatial dimension exactly.
            n, c, h, w = x.shape
            return (
                x.reshape(n, c, h, 1, w, 1)
                .expand(n, c, h, 2, w, 2)
                .reshape(n, c, 2 * h, 2 * w)
            )
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))

        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )

        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if (
                    cache_x.shape[2] < 2
                    and feat_cache[idx] is not None
                    and feat_cache[idx] != "Rep"
                ):
                    # A one-frame chunk also needs the preceding frame for the next convolution.
                    cache_x = cat_frames(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ]
                    )
                if (
                    cache_x.shape[2] < 2
                    and feat_cache[idx] is not None
                    and feat_cache[idx] == "Rep"
                ):
                    cache_x = cat_frames(
                        [torch.zeros_like(cache_x).to(cache_x.device), cache_x]
                    )
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1

                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(cat_frames([feat_cache[idx][:, :, -1:, :, :], x]))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x, cache, index):
        residual = self.shortcut(x)
        return run_layers(self.residual, x, cache, index) + residual


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = (
            self.to_qkv(x)
            .reshape(b * t, 1, c * 3, -1)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        return x + identity


def cached_convolution(layer, x, cache, index):
    slot = index[0]
    previous = cache[slot]
    tail = x[:, :, -2:].clone()
    if tail.shape[2] == 1 and previous is not None:
        tail = cat_frames([previous[:, :, -1:], tail])
    cache[slot] = tail
    index[0] += 1
    return layer(x, previous)


def run_layers(layers, x, cache, index):
    for layer in layers:
        if isinstance(layer, CausalConv3d):
            x = cached_convolution(layer, x, cache, index)
        elif isinstance(layer, (ResidualBlock, Resample)):
            x = layer(x, cache, index)
        else:
            x = layer(x)
    return x


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(True, True, False),
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in (1, *dim_mult)]
        scale = 1.0

        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        downsamples = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, cache, index):
        x = cached_convolution(self.conv1, x, cache, index)
        x = run_layers(self.downsamples, x, cache, index)
        x = run_layers(self.middle, x, cache, index)
        x = run_layers(self.head, x, cache, index)
        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_upsample=(False, True, True),
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)

        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        upsamples = []
        for i, (in_dim, out_dim) in enumerate(itertools.pairwise(dims)):
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            if i != len(dim_mult) - 1:
                mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 3, 3, padding=1),
        )

    def forward(self, x, cache, index):
        x = cached_convolution(self.conv1, x, cache, index)
        x = run_layers(self.middle, x, cache, index)
        x = run_layers(self.upsamples, x, cache, index)
        x = run_layers(self.head, x, cache, index)
        return x


def latent_stats(reference):
    mean = [
        -0.7571,
        -0.7089,
        -0.9113,
        0.1075,
        -0.1745,
        0.9653,
        -0.1517,
        1.5508,
        0.4134,
        -0.0715,
        0.5517,
        -0.3632,
        -0.1922,
        -0.9497,
        0.2503,
        -0.2921,
    ]
    std = [
        2.8184,
        1.4541,
        2.3275,
        2.6558,
        1.2196,
        1.7708,
        2.6052,
        2.0743,
        3.2687,
        2.1526,
        2.8652,
        1.5579,
        1.6382,
        1.1253,
        2.8251,
        1.9160,
    ]
    # Take the reciprocal at full precision before casting to the latent dtype.
    mean = torch.tensor(mean, dtype=torch.float32).to(reference)
    inv_std = torch.tensor(std, dtype=torch.float32).reciprocal().to(reference)
    return mean.view(1, 16, 1, 1, 1), inv_std.view(1, 16, 1, 1, 1)


class ObservationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder3d(
            dim=96, z_dim=32, temperal_downsample=[False, True, True]
        )
        self.conv1 = CausalConv3d(32, 32, 1)
        self.cache_size = sum(
            isinstance(m, CausalConv3d) for m in self.encoder.modules()
        )

    def forward(self, image):
        encoded = self.encoder(image.to(torch.bfloat16), [None] * self.cache_size, [0])
        latent = self.conv1(encoded).chunk(2, dim=1)[0]
        mean, inv_std = latent_stats(latent)
        return (latent - mean) * inv_std


class DisplacementDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2 = CausalConv3d(16, 16, 1)
        self.decoder = Decoder3d(
            dim=96, z_dim=16, temperal_upsample=[True, True, False]
        )
        self.cache_size = sum(
            isinstance(m, CausalConv3d) for m in self.decoder.modules()
        )

    def forward(self, latent):
        mean, inv_std = latent_stats(latent)
        chunks = self.conv2(latent / inv_std + mean).split(1, dim=2)
        cache = [None] * self.cache_size
        frames = [self.decoder(chunk, cache, [0]) for chunk in chunks]
        return cat_frames(frames)[:, :, :22].float()
