"""Train the Aftermath D/V/A model on CUDA GPUs with torchrun."""

import argparse
import hashlib
import itertools
import math
import os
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
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            rgb_latent = encoders[0](rgb)
            xyz_latent = encoders[1](xyz)
        return model(rgb_latent, xyz_latent, xyz, pixels, *action)


def loader(data, world, rank, workers, shuffle):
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
        pin_memory=True,
        **kwargs,
    )


@torch.no_grad()
def validate(model, encoders, batches, device, world, rank):
    model.eval()
    totals = torch.zeros(2, 5, device=device, dtype=torch.float64)
    summary = torch.zeros(2, len(metrics.NAMES), device=device, dtype=torch.float64)
    for i, sample in enumerate(batches):
        inputs, pixels, supervision, observed = to_device(sample, device)
        preds = forward(model, encoders, inputs, pixels)
        # Padded tail samples keep the same FSDP collectives on every rank.
        if i * world + rank < len(batches.dataset):
            totals[0] += components(preds, supervision).double()
            totals[1] += denominators(supervision)
            row = metrics.scores(preds[0], supervision[0][0], *observed)
            valid = row.isfinite()
            summary[0] += torch.where(valid, row, 0.0)
            summary[1] += valid
    dist.all_reduce(totals)
    dist.all_reduce(summary)
    values = (summary[0] / summary[1]).tolist()
    return {"loss": objective(*totals).item(), **dict(zip(metrics.NAMES, values))}


def train(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    batch_size, lr, warmup = settings(args.variant)
    if batch_size % world:
        raise ValueError(f"Number of GPUs must divide the global batch of {batch_size}")
    accum = batch_size // world
    data = Clips(args.train, args.variant)
    batches = loader(data, world, rank, args.workers, True)
    validation = None
    if args.val:
        val = Clips(args.val, args.variant, validation=True)
        if {r["id"] for r in data.rows} & {r["id"] for r in val.rows}:
            raise ValueError("Training and validation clip ids overlap")
        validation = loader(val, world, rank, args.workers, False)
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
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    epoch_start, updates = (
        checkpoints.restore(args.resume, model, optimizer, recipe)
        if args.resume
        else (0, 0)
    )
    if rank == 0:
        print(
            f"Training {args.variant} on {world} GPUs, global batch {batch_size}, {steps} updates per epoch",
            flush=True,
        )
    for epoch in range(epoch_start + 1, args.epochs + 1):
        batches.sampler.set_epoch(epoch - 1)
        model.train()
        iterator = iter(batches)
        for _ in range(steps):
            group = list(itertools.islice(iterator, accum))
            counts = sum(denominators(sample[2]) for sample in group).to(device)
            dist.all_reduce(counts)
            if counts.sum() == 0:
                raise ValueError(
                    "An optimizer update contains no eligible scene supervision"
                )
            for g in optimizer.param_groups:
                g["lr"] = rate(g["peak"], g["floor"], updates, total, warmup)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for sample in group:
                inputs, pixels, supervision = to_device(sample, device)
                predictions = forward(model, encoders, inputs, pixels)
                loss = objective(components(predictions, supervision), counts)
                (loss * world).backward()  # FSDP averages gradients across ranks.
                loss_sum += loss.detach()
            grad = model.clip_grad_norm_(1.0)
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
            score = validate(model, encoders, validation, device, world, rank)
            if rank == 0:
                print(
                    "validation "
                    + "  ".join(f"{key} {v:.5f}" for key, v in score.items()),
                    flush=True,
                )
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoints.save(args.output, model, optimizer, recipe, epoch, updates)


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
    args = parser.parse_args()
    if min(args.epochs, args.save_every) < 1 or args.workers < 0:
        parser.error("Invalid epoch, save interval or worker count")
    if "LOCAL_RANK" not in os.environ:
        parser.error(
            "Launch with torchrun --standalone --nproc-per-node=... -m aftermath.training.train"
        )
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
