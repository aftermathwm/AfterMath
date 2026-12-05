"""Initialize and train the three causal forecasting branches from TrackCraft3R."""

from contextlib import nullcontext
from copy import deepcopy

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..backbone import Backbone, TrajectoryHeadRefiner
from ..surface import SurfaceAdapter
from ..vae import DisplacementDecoder, ObservationEncoder, cat_frames, latent_stats
from ..weights import BASE_REVISION
from .objective import SCALES

BRANCHES = ("displacement", "velocity", "acceleration")


class FixedOffsetLinear(nn.Linear):
    """Optimize the dense matrix while retaining the pretrained low-rank offset."""

    def __init__(self, base, offset_a, offset_b):
        super().__init__(
            base.in_features, base.out_features, base.bias is not None, device="meta"
        )
        self.weight = base.weight
        self.bias = base.bias
        self.register_buffer("offset_a", offset_a.to(torch.bfloat16), persistent=False)
        self.register_buffer("offset_b", offset_b.to(torch.bfloat16), persistent=False)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(
            F.linear(x, self.offset_a), self.offset_b
        )


class TemporalDecoder(DisplacementDecoder):
    def _chunk(self, frame, *previous):
        cache = list(previous)
        # During frame recomputation, keep large convolution activations in host RAM.
        offload = (
            torch.autograd.graph.save_on_cpu(device_type="neuron")
            if frame.device.type == "neuron" and torch.is_grad_enabled()
            else nullcontext()
        )
        with offload:
            output = self.decoder(frame, cache, [0])
        return (output, *cache)

    def _sequence(self, latent):
        if latent.device.type == "neuron" and not torch.is_grad_enabled():
            # The outer checkpoint executes its first pass without recording gradients.
            return super().forward(latent)
        mean, inv_std = latent_stats(latent)
        chunks = self.conv2(latent / inv_std + mean).split(1, dim=2)
        cache = [None] * self.cache_size
        frames = []
        offload = (
            torch.autograd.graph.save_on_cpu(device_type="neuron")
            if latent.device.type == "neuron"
            else nullcontext()
        )
        # Causal caches connect adjacent frames and must retain their gradients.
        with offload:
            for chunk in chunks:
                output, *cache = checkpoint(
                    self._chunk,
                    chunk,
                    *cache,
                    use_reentrant=latent.device.type == "neuron",
                    preserve_rng_state=False,
                )
                frames.append(output)
        return cat_frames(frames)[:, :, :22].float()

    def forward(self, latent):
        if not torch.is_grad_enabled():
            return super().forward(latent)
        return checkpoint(
            self._sequence, latent, use_reentrant=True, preserve_rng_state=False
        )


class ForecastTraining(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.surface = SurfaceAdapter()
        self.rgb_mask_latent = nn.Parameter(torch.empty(1, 16, 1, 1, 1))
        self.pj_mask_latent = nn.Parameter(torch.empty(1, 16, 1, 1, 1))
        self.decoders = nn.ModuleDict({"displacement": TemporalDecoder()})

    def forward(
        self,
        rgb,
        xyz,
        pointmap,
        pixels,
        features,
        anchors,
        centers,
        scales,
        hierarchy,
        present,
    ):
        def extend(observed, mask):
            _, channels, _, h, w = observed.shape
            return torch.cat(
                (observed, mask.to(observed).expand(1, channels, 6, h, w)), dim=2
            )

        action = self.surface(features, anchors, centers, scales, hierarchy, present)
        tokens, time, h, w = self.backbone.scene_features(
            extend(rgb, self.rgb_mask_latent),
            extend(xyz, self.pj_mask_latent),
            action,
            present,
            checkpoint_blocks=self.training,
        )
        heads = (self.backbone.head, self.velocity_head, self.acceleration_head)
        x, y = pixels.T
        result = []
        for name, head, scale in zip(BRANCHES, heads, SCALES):
            latent = self.backbone.latent_grid(head(tokens, time), h, w)
            dense = self.decoders[name](latent)
            sampled = dense[0, :, :, y, x].permute(1, 2, 0)
            if name == "displacement":
                sampled = sampled + pointmap[0, :, 0, y, x].T
            else:
                sampled = sampled * (scale / SCALES[0])
            result.append(sampled)
        return tuple(result)


def release_key(name):
    module, _, field = name.partition(".")
    if module == "surface":
        return "surface_action_adapter." + field
    if module == "decoders":
        return "temporal_decoders." + field
    if module in ("velocity_head", "acceleration_head"):
        return "pipe.dit." + module.replace("_head", "_latent_head.") + field
    if module == "backbone":
        path, _, param = field.rpartition(".")
        if path.startswith("blocks.") and path.endswith(
            (".q", ".k", ".v", ".o", ".ffn.0", ".ffn.2")
        ):
            return "pipe.dit." + path + ".base_layer." + param
        return "pipe.dit." + field
    return name


def initialize(base, device, seed=7):
    base = base or hf_hub_download(
        "trackcraft3r/checkpoint", "model.safetensors", revision=BASE_REVISION
    )
    with torch.device("meta"):
        model = ForecastTraining()
        encoders = nn.ModuleList([ObservationEncoder(), ObservationEncoder()])
    with safe_open(str(base), framework="pt", device="cpu") as weights:

        def load(module, key, dtype):
            params = {
                name: weights.get_tensor(key(name)).to(torch.bfloat16).to(dtype)
                for name in module.state_dict()
            }
            module.load_state_dict(params, assign=True, strict=True)

        for encoder, prefix in zip(encoders, ("pipe.vae.model.", "pipe.vae_pj.model.")):
            load(encoder, lambda n, prefix=prefix: prefix + n, torch.bfloat16)
        # All randomly initialized tensors are confined to the learned action, refinement and mask modules.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 505)
            model.backbone.trajectory_refiner = TrajectoryHeadRefiner(1536)
            torch.random.default_generator.manual_seed(seed + 303)
            model.surface = SurfaceAdapter()
            for p in (
                model.surface.modality,
                model.surface.frame_embedding.weight,
                model.surface.hand_embedding.weight,
            ):
                nn.init.normal_(p, std=0.02)
            torch.random.default_generator.manual_seed(seed)
            for name in ("rgb_mask_latent", "pj_mask_latent"):
                setattr(model, name, nn.Parameter(torch.randn(1, 16, 1, 1, 1) * 0.02))
        params = {
            name: weights.get_tensor(release_key("backbone." + name))
            .to(torch.bfloat16)
            .float()
            for name in model.backbone.state_dict()
            if not name.startswith("trajectory_refiner.")
        }
        missing = model.backbone.load_state_dict(params, assign=True, strict=False)
        if missing.unexpected_keys or any(
            not k.startswith("trajectory_refiner.") for k in missing.missing_keys
        ):
            raise ValueError("Incomplete pretrained backbone")
        for path, module in list(model.backbone.named_modules()):
            if (
                isinstance(module, nn.Linear)
                and path.startswith("blocks.")
                and path.endswith((".q", ".k", ".v", ".o", ".ffn.0", ".ffn.2"))
            ):
                prefix = "pipe.dit." + path
                parent, _, child = path.rpartition(".")
                setattr(
                    model.backbone.get_submodule(parent),
                    child,
                    FixedOffsetLinear(
                        module,
                        weights.get_tensor(prefix + ".lora_A.default.weight"),
                        weights.get_tensor(prefix + ".lora_B.default.weight"),
                    ),
                )
        load(
            model.decoders["displacement"],
            lambda n: "pipe.vae.model." + n,
            torch.float32,
        )
    for branch in BRANCHES[1:]:
        model.decoders[branch] = deepcopy(model.decoders["displacement"])
        setattr(model, branch + "_head", deepcopy(model.backbone.head))
    return model, encoders.requires_grad_(False).eval().to(device)


def group_name(name):
    if name.startswith("surface."):
        return "action"
    if name.startswith("decoders."):
        return "decoder"
    if not name.startswith("backbone.") or name.startswith(
        ("backbone.patch_embedding.", "backbone.trajectory_refiner.", "backbone.head.")
    ):
        return "head"
    return "backbone"
