"""Save resumable GPU state and an inference-ready checkpoint together."""

import json
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint.optimizer import load_sharded_optimizer_state_dict
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)

from .network import release_key


@contextmanager
def primary_io():
    """Make a rank-zero filesystem error visible to every checkpoint writer."""
    status = [None]
    try:
        yield dist.get_rank() == 0
    except Exception as exc:
        status[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"Could not publish checkpoint: {status[0]}")


def save(directory, model, optimizer, recipe, epoch, updates):
    rank = dist.get_rank()
    final = directory / f"epoch-{epoch:03}"
    name = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(name, src=0)
    pending = directory / f".{final.name}-{name[0]}"
    with primary_io() as primary:
        if primary:
            if final.exists():
                raise FileExistsError(final)
            pending.mkdir(parents=True)
    weights, optim = get_state_dict(model, optimizer)
    dcp.save({"model": weights, "optimizer": optim}, checkpoint_id=pending / "resume")
    del weights, optim
    full = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    with primary_io() as primary:
        if primary:
            export = {
                release_key(k): v.detach().cpu().contiguous() for k, v in full.items()
            }
            save_file(
                export,
                str(pending / f"checkpoint_{recipe['variant']}.safetensors"),
                metadata={"variant": recipe["variant"], "format": "aftermath-dva"},
            )
            (pending / "state.json").write_text(
                json.dumps(
                    {"recipe": recipe, "epoch": epoch, "updates": updates}, indent=2
                )
                + "\n"
            )
            pending.rename(final)


def restore(directory, model, optimizer, recipe):
    directory = Path(directory)
    info = json.loads((directory / "state.json").read_text())
    if info["recipe"] != recipe:
        raise ValueError(
            "The dataset, preset and learning-rate schedule must match the saved training state"
        )
    weights = get_model_state_dict(model)
    reader = dcp.FileSystemReader(directory / "resume")
    dcp.load({"model": weights}, storage_reader=reader)
    # AdamW initializes moments lazily. Allocate the saved shards from their
    # metadata, including groups that own no local parameter on a given rank.
    optim = load_sharded_optimizer_state_dict(weights, "optimizer", reader)["optimizer"]
    set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=optim)
    return info["epoch"], info["updates"]
