"""Forecast query trajectories from an observation and a supplied action."""

import numpy as np
import torch
from torch import nn

from .backbone import Backbone
from .geometry import prepare
from .surface import SurfaceAdapter
from .vae import DisplacementDecoder, ObservationEncoder
from .weights import resolve_files, restore


class Aftermath(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_encoder = ObservationEncoder()
        self.xyz_encoder = ObservationEncoder()
        self.surface = SurfaceAdapter()
        self.backbone = Backbone()
        self.decoder = DisplacementDecoder()
        self.rgb_mask_latent = nn.Parameter(torch.empty(1, 16, 1, 1, 1))
        self.pj_mask_latent = nn.Parameter(torch.empty(1, 16, 1, 1, 1))

    @classmethod
    def from_pretrained(
        cls, variant="joint", *, checkpoint=None, base=None, device="cuda"
    ):
        """Load a published variant, optionally from local Safetensors files."""
        if str(device).split(":")[0] == "neuron":
            from .neuron import device_for_rank

            device_for_rank()
        device = torch.device(device)
        if device.type == "cuda":
            with torch.cuda.device(
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            ):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("A BF16-capable CUDA GPU is required")
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        elif device.type != "neuron":
            raise ValueError("Select a cuda or neuron device")
        files = resolve_files(variant, checkpoint, base)
        with torch.device("meta"):
            model = cls()
        with torch.autocast(device.type, enabled=False):
            restore(model, *files, device, variant)
        return model.requires_grad_(False).eval()

    def forward(self, rgb, xyz, features, anchors, centers, scales, hierarchy, present):
        rgb_latent = self.rgb_encoder(rgb)
        xyz_latent = self.xyz_encoder(xyz)

        def extend(observed, mask):
            _, channels, _, h, w = observed.shape
            return torch.cat(
                (observed, mask.to(observed).expand(1, channels, 6, h, w)), dim=2
            )

        action = self.surface(features, anchors, centers, scales, hierarchy, present)
        latent = self.backbone(
            extend(rgb_latent, self.rgb_mask_latent),
            extend(xyz_latent, self.pj_mask_latent),
            action,
            present,
        )
        return self.decoder(latent)

    @torch.inference_mode()
    def predict(self, observation, surfaces):
        """Return float32 camera-space XYZ with shape (22, queries, 3)."""
        inputs, pixels, mean, scale = prepare(observation, surfaces)
        device = self.rgb_mask_latent.device
        inputs = [value.to(device) for value in inputs]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            delta = self(*inputs)
        pixels = torch.as_tensor(pixels, device=device)
        tracks = (
            (delta + inputs[1].float())[0, :, :, pixels[:, 1], pixels[:, 0]]
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        tracks[0] = (
            inputs[1][0, :, 0, pixels[:, 1], pixels[:, 0]].T.float().cpu().numpy()
        )
        return np.asarray(tracks * scale + mean, dtype=np.float32)
