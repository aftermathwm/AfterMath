"""Train the Aftermath D/V/A model with torchrun on CUDA or Trainium."""

import argparse
import hashlib
import itertools
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import DataLoader, DistributedSampler

from ..backbone import TransformerBlock
from ..surface import SurfaceAdapter
from ..weights import VARIANTS
from . import checkpoints, metrics
from .data import Clips
from .network import TemporalDecoder, group_name, initialize
from .objective import components, denominators, objective


def settings(variant):
    if variant == "human":
        return 64, 5e-5, 100
    return 128, math.sqrt(2) * 5e-5, 50


def rate(peak, floor, step, total, warmup):
    if step < warmup:
        return floor + (peak - floor) * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2


def to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device, non_blocking=True)
    return tuple(to_device(x, device) for x in item)


def forward(model, encoders, inputs, pixels):
    rgb, xyz, *action = inputs
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16):
        with torch.no_grad():
            rgb_latent = encoders[0](rgb)
            xyz_latent = encoders[1](xyz)
        return model(rgb_latent, xyz_latent, xyz, pixels, *action)


def loader(data, world, rank, workers, shuffle, device):
    sampler = DistributedSampler(
        data, num_replicas=world, rank=rank, shuffle=shuffle, seed=7
    )
    kwargs = (
        {"multiprocessing_context": "spawn", "persistent_workers": True}
        if workers
        else {}
    )
    return DataLoader(
        data,
        batch_size=None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        **kwargs,
    )


@torch.no_grad()
def validate(model, encoders, batches, device, world, rank, host_group):
    model.eval()
    reduction_device = "cpu" if host_group is not None else device
    totals = torch.zeros(2, 5, device=reduction_device, dtype=torch.float64)
    summary = torch.zeros(
        2, len(metrics.NAMES), device=reduction_device, dtype=torch.float64
    )
    for i, sample in enumerate(batches):
        inputs, pixels, supervision, observed = to_device(sample, device)
        preds = forward(model, encoders, inputs, pixels)
        # Padded tail samples keep the same FSDP collectives on every rank.
        if i * world + rank < len(batches.dataset):
            totals[0] += components(preds, supervision).to(
                reduction_device, torch.float64
            )
            totals[1] += denominators(sample[2]).to(reduction_device)
            row = metrics.scores(
                preds[0].to(reduction_device),
                supervision[0][0].to(reduction_device),
                *(x.to(reduction_device) for x in observed),
            )
            valid = row.isfinite()
            summary[0] += torch.where(valid, row, 0.0)
            summary[1] += valid
    dist.all_reduce(totals, group=host_group)
    dist.all_reduce(summary, group=host_group)
    values = (summary[0] / summary[1]).tolist()
    return {"loss": objective(*totals).item(), **dict(zip(metrics.NAMES, values))}


def train(args, device):
    neuron = device.type == "neuron"
    host_group = dist.new_group(backend="gloo") if neuron else None
    rank, world = dist.get_rank(), dist.get_world_size()
    batch_size, lr, warmup = settings(args.variant)
    if batch_size % world:
        raise ValueError(
            f"Number of ranks must divide the global batch of {batch_size}"
        )
    accum = batch_size // world
    data = Clips(args.train, args.variant)
    batches = loader(data, world, rank, args.workers, True, device)
    validation = None
    if args.val:
        val = Clips(args.val, args.variant, validation=True)
        if {r["id"] for r in data.rows} & {r["id"] for r in val.rows}:
            raise ValueError("Training and validation clip ids overlap")
        validation = loader(val, world, rank, args.workers, False, device)
    steps = math.ceil(len(batches) / accum)
    total = args.epochs * steps
    recipe = {
        "variant": args.variant,
        "epochs": args.epochs,
        "global_batch": batch_size,
        "updates_per_epoch": steps,
        "manifest_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "seed": 7,
    }
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory or pass --resume")
    torch.manual_seed(7)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    base, encoders = initialize(args.base, device)
    if neuron:
        from ..neuron import offload_optimizer_moments, shard_model

        model = shard_model(base, world)
        # FSDP2 replaces parameters with DTensors, preserving their module names.
        params = {name: [] for name in ("backbone", "decoder", "head", "action")}
        for name, p in model.named_parameters():
            params[group_name(name)].append(p)
    else:
        # Record group membership before FSDP decorates parameter names; use_orig_params preserves identities.
        params = {name: [] for name in ("backbone", "decoder", "head", "action")}
        for name, p in base.named_parameters():
            params[group_name(name)].append(p)
        model = FSDP(
            base,
            device_id=device,
            use_orig_params=True,
            auto_wrap_policy=ModuleWrapPolicy(
                {TransformerBlock, TemporalDecoder, SurfaceAdapter}
            ),
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.bfloat16,
                cast_root_forward_inputs=False,
            ),
            limit_all_gathers=True,
        )
    groups = [
        {
            "params": params[name],
            "name": name,
            "lr": lr * mult,
            "peak": lr * mult,
            "floor": lr * (0.2 if name == "decoder" else 0.1),
        }
        for name, mult in (("backbone", 1), ("decoder", 2), ("head", 4), ("action", 8))
    ]
    optimizer = torch.optim.AdamW(
        groups, weight_decay=0.01, fused=not neuron, foreach=False
    )
    if neuron:
        from . import neuron_checkpoints as checkpoint_io
    else:
        checkpoint_io = checkpoints
    epoch_start, updates = (
        checkpoint_io.restore(args.resume, model, optimizer, recipe)
        if args.resume
        else (0, 0)
    )
    if rank == 0:
        print(
            f"Training {args.variant} on {world} {device.type} ranks, global batch {batch_size}, {steps} updates per epoch",
            flush=True,
        )
    for epoch in range(epoch_start + 1, args.epochs + 1):
        batches.sampler.set_epoch(epoch - 1)
        model.train()
        iterator = iter(batches)
        for _ in range(steps):
            group = list(itertools.islice(iterator, accum))
            counts = sum(denominators(sample[2]) for sample in group)
            if not neuron:
                counts = counts.to(device)
            dist.all_reduce(counts, group=host_group)
            counts = counts.float().to(device) if neuron else counts
            if counts.sum() == 0:
                raise ValueError(
                    "An optimizer update contains no eligible scene supervision"
                )
            for g in optimizer.param_groups:
                g["lr"] = rate(g["peak"], g["floor"], updates, total, warmup)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            with offload_optimizer_moments(optimizer) if neuron else nullcontext():
                for sample in group:
                    inputs, pixels, supervision = to_device(sample, device)
                    offload = (
                        torch.autograd.graph.save_on_cpu(device_type="neuron")
                        if neuron
                        else nullcontext()
                    )
                    with offload:
                        predictions = forward(model, encoders, inputs, pixels)
                        loss = objective(components(predictions, supervision), counts)
                    (loss * world).backward()  # FSDP averages gradients across ranks.
                    loss_sum += loss.detach()
            grad = (
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
                if neuron
                else model.clip_grad_norm_(1.0)
            )
            if not torch.isfinite(grad):
                raise FloatingPointError("Nonfinite gradient norm")
            optimizer.step()
            updates += 1
            dist.all_reduce(loss_sum)
            if rank == 0:
                print(
                    f"epoch {epoch}/{args.epochs}  update {updates}/{total}  loss {loss_sum.item():.6f}",
                    flush=True,
                )
        if validation is not None:
            if neuron:
                import torch_neuronx

                # Return gradient storage to the runtime for validation kernels.
                optimizer.zero_grad(set_to_none=True)
                torch_neuronx.empty_cache()
            score = validate(
                model, encoders, validation, device, world, rank, host_group
            )
            if rank == 0:
                print(
                    "validation "
                    + "  ".join(f"{key} {v:.5f}" for key, v in score.items()),
                    flush=True,
                )
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint_io.save(args.output, model, optimizer, recipe, epoch, updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument(
        "--train", type=Path, required=True, help="Training clip manifest"
    )
    parser.add_argument("--val", type=Path, help="Held-out clip manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--base", type=Path, help="Local TrackCraft3R model.safetensors"
    )
    parser.add_argument(
        "--resume", type=Path, help="A completed epoch checkpoint directory"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "neuron"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.save_every) < 1 or args.workers < 0:
        parser.error("Invalid epoch, save interval or worker count")
    if "LOCAL_RANK" not in os.environ:
        parser.error(
            "Launch with torchrun --standalone --nproc-per-node=... -m aftermath.training.train"
        )
    if args.device == "neuron":
        from ..neuron import device_for_rank

        device = device_for_rank(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("neuron")
    else:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA GPU is required")
        dist.init_process_group("nccl")
    try:
        train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
