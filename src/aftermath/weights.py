"""Resolve the two Safetensors files and restore the forecasting network."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

VARIANTS = ("human", "robot", "joint")
AFTERMATH_REVISION = "02e0ee35775a8c3c2857344c0e3c9183ebe228f9"
BASE_REVISION = "e397c1050bd540062cbd6642ba06a344ca80f116"


def resolve_files(variant, checkpoint, base):
    if variant not in VARIANTS:
        raise ValueError(f"Choose a checkpoint from {VARIANTS}")
    checkpoint = (
        Path(checkpoint)
        if checkpoint
        else hf_hub_download(
            "MichaelYe/aftermath",
            f"checkpoint_{variant}.safetensors",
            revision=AFTERMATH_REVISION,
        )
    )
    base = (
        Path(base)
        if base
        else hf_hub_download(
            "trackcraft3r/checkpoint", "model.safetensors", revision=BASE_REVISION
        )
    )
    return str(checkpoint), str(base)


@torch.no_grad()
def restore(model, checkpoint, base, device, variant):
    with (
        safe_open(checkpoint, framework="pt", device="cpu") as weights,
        safe_open(base, framework="pt", device="cpu") as frozen,
    ):
        if (weights.metadata() or {}).get("variant") != variant:
            raise ValueError(f"The selected checkpoint must be the {variant} variant")
        state = {}
        for name in model.state_dict():
            module, _, field = name.partition(".")
            if module in ("rgb_encoder", "xyz_encoder"):
                prefix = "pipe.vae" if module == "rgb_encoder" else "pipe.vae_pj"
                value = frozen.get_tensor(f"{prefix}.model.{field}").to(device)
            elif module == "backbone":
                key = "pipe.dit." + field
                path, parameter = key.rsplit(".", 1)
                if field.startswith("blocks.") and path.endswith(
                    (".q", ".k", ".v", ".o", ".ffn.0", ".ffn.2")
                ):
                    value = weights.get_tensor(f"{path}.base_layer.{parameter}").to(
                        device
                    )
                    if parameter == "weight":
                        a = frozen.get_tensor(f"{path}.lora_A.default.weight").to(
                            device, torch.float32
                        )
                        b = frozen.get_tensor(f"{path}.lora_B.default.weight").to(
                            device, torch.float32
                        )
                        value = torch.addmm(value.float(), b, a)
                else:
                    value = weights.get_tensor(key).to(device)
            elif module == "decoder":
                value = weights.get_tensor(
                    "temporal_decoders.displacement." + field
                ).to(device)
            elif module == "surface":
                value = weights.get_tensor("surface_action_adapter." + field).to(device)
            else:
                value = weights.get_tensor(name).to(device)
            state[name] = value
        model.load_state_dict(state, assign=True, strict=True)
