"""Resumable native FSDP2 checkpoints and portable inference exports."""

import json
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

from .network import release_key


def save(directory, model, optimizer, recipe, epoch, updates):
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    weights, state = get_state_dict(model, optimizer, options=options)
    group = dist.group.WORLD
    success = torch.ones(1, device=next(model.parameters()).device)
    error = None
    if dist.get_rank() == 0:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            final = directory / f"epoch-{epoch:03}"
            if final.exists():
                raise FileExistsError(final)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                stage = Path(tmp) / "checkpoint"
                stage.mkdir()
                torch.save({"model": weights, "optimizer": state}, stage / "resume.pt")
                export = {
                    release_key(k): v.detach().cpu().contiguous()
                    for k, v in weights.items()
                }
                save_file(
                    export,
                    str(stage / f"checkpoint_{recipe['variant']}.safetensors"),
                    metadata={"variant": recipe["variant"], "format": "aftermath-dva"},
                )
                (stage / "state.json").write_text(
                    json.dumps(dict(epoch=epoch, updates=updates, recipe=recipe))
                )
                stage.rename(final)
        except Exception as exc:
            success.zero_()
            error = exc
    dist.broadcast(success, src=0, group=group)
    if not success.item():
        raise RuntimeError("Rank zero could not publish the checkpoint") from error


def restore(directory, model, optimizer, recipe):
    directory = Path(directory)
    info = json.loads((directory / "state.json").read_text())
    if info["recipe"] != recipe:
        raise ValueError("Checkpoint training recipe does not match the current run")
    state = torch.load(
        directory / "resume.pt", map_location="cpu", mmap=True, weights_only=True
    )
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
        options=StateDictOptions(full_state_dict=True),
    )
    return info["epoch"], info["updates"]
