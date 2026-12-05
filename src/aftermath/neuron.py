"""Native Trainium device selection and bounded-memory attention."""

import os
from contextlib import contextmanager

import torch
from torch.nn import functional as F


@contextmanager
def offload_optimizer_moments(optimizer):
    """Keep local AdamW shards in host memory while computing gradients."""
    import torch_neuronx
    from torch.distributed.tensor import DTensor

    parked = []
    try:
        for parameter, state in optimizer.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in state:
                    continue
                moment = state[key]
                if not isinstance(moment, DTensor):
                    raise TypeError("Expected a sharded FSDP2 AdamW moment")
                shard = moment.to_local().detach().cpu()
                parked.append(
                    (
                        state,
                        key,
                        shard,
                        parameter.device,
                        moment.device_mesh,
                        moment.placements,
                        moment.shape,
                        moment.stride(),
                    )
                )
                del state[key], moment
        torch_neuronx.empty_cache()
        yield
    finally:
        for state, key, shard, device, mesh, placements, shape, stride in parked:
            state[key] = DTensor.from_local(
                shard.to(device), mesh, placements, shape=shape, stride=stride
            )


def device_for_rank(rank=None):
    # Pin each process before TorchNeuron initializes the Neuron runtime.
    if rank is not None:
        visible = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
        if visible:
            cores = []
            for group in visible.split(","):
                start, _, stop = group.partition("-")
                cores.extend(range(int(start), int(stop or start) + 1))
            if len(cores) < int(os.environ.get("LOCAL_WORLD_SIZE", "1")) or rank >= len(
                cores
            ):
                raise ValueError(
                    "Provide one visible logical NeuronCore per local torchrun rank"
                )
            rank = cores[rank]
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(rank)
    try:
        import torch_neuronx  # noqa: F401

        return torch.device("neuron")
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Install native TorchNeuron in a Trainium2 or Trainium3 environment"
        ) from exc


def masked_attention(q, k, v, heads, valid):
    """Mask key columns using an extra dot-product channel; keep sequence shapes fixed."""
    batch, length, width = q.shape
    d = width // heads
    query_length = (length + 127) // 128 * 128
    key_length = (length + 511) // 512 * 512
    channels = (d + 128) // 128 * 128
    q, k, v = (x.unflatten(-1, (heads, d)).transpose(1, 2) for x in (q, k, v))
    invalid = F.pad(~valid, (0, key_length - length), value=True)
    penalty = invalid.to(q.dtype)[None, None, :, None].expand(batch, 1, -1, -1) * -2048
    chunks = []
    for start in range(0, heads, 3):
        qq, kk, vv = (x[:, start : start + 3] for x in (q, k, v))
        qq = F.pad(
            torch.cat((qq, torch.ones_like(qq[..., :1])), dim=-1),
            (0, channels - d - 1, 0, query_length - length),
        )
        kk = F.pad(kk, (0, 0, 0, key_length - length))
        kk = F.pad(
            torch.cat((kk, penalty.expand(-1, kk.shape[1], -1, -1)), dim=-1),
            (0, channels - d - 1),
        )
        vv = F.pad(vv, (0, 0, 0, key_length - length))
        x = F.scaled_dot_product_attention(qq, kk, vv, scale=d**-0.5)
        chunks.append(x[:, :, :length])
    return torch.cat(chunks, dim=1).transpose(1, 2).flatten(2) * valid[None, :, None]


def _register_bounded_attention():
    from nkilib.core.attention.attention_cte import attention_cte
    from torch_neuronx import nki_op
    from torch_neuronx.nki_hop import wrap_nki

    kernel = wrap_nki(attention_cte)
    cores = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

    @nki_op("aftermath::bounded_attention", mutates_args={})
    def bounded_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, count: torch.Tensor
    ) -> torch.Tensor:
        rows = q.shape[:2] + (1,)
        lower = torch.zeros(rows, dtype=torch.float32, device=q.device)
        upper = count.reshape(1, 1, 1).expand(rows).contiguous()
        return kernel[(cores,)](
            q,
            k,
            v,
            scale=1.0,
            causal_mask=False,
            tp_q=True,
            tp_k=True,
            bound_min=lower,
            bound_max=upper,
        )

    return bounded_attention


_bounded_attention = None


def pack_keys(valid):
    """Order the keys so the valid ones come first, for attention over the leading valid prefix."""
    global _bounded_attention
    if _bounded_attention is None:
        # Register the kernel op before tracing; registration cannot happen inside a compiled graph.
        _bounded_attention = _register_bounded_attention()
    host = valid.cpu()
    order = torch.argsort((~host).to(torch.int8), stable=True)
    count = torch.tensor([float(host.sum())])
    return valid, order.to(valid.device), count.to(valid.device)


def packed_attention(q, k, v, heads, packed):
    """Inference attention over valid keys with the NKI flash kernel; matches masked_attention."""
    valid, order, count = packed
    batch, length, width = q.shape
    d = width // heads
    query_length = (length + 127) // 128 * 128
    key_length = (length + 511) // 512 * 512
    k, v = k.index_select(1, order), v.index_select(1, order)
    q, k, v = (
        x.unflatten(-1, (heads, d)).transpose(1, 2).flatten(0, 1) for x in (q, k, v)
    )
    # The kernel's bounded path takes the softmax scale folded into the queries.
    q = F.pad(q * d**-0.5, (0, 0, 0, query_length - length))
    k, v = (F.pad(x, (0, 0, 0, key_length - length)) for x in (k, v))
    x = _bounded_attention(q, k, v, count)[:, :length]
    return (
        x.unflatten(0, (batch, heads)).transpose(1, 2).flatten(2) * valid[None, :, None]
    )


def compiled(module):
    """Compile a module once for Neuron inference; every call with the same shapes reuses the graph."""
    if not hasattr(module, "_neuron_forward"):
        module._neuron_forward = torch.compile(
            module.forward, backend="neuron", fullgraph=True, dynamic=False
        )
    return module._neuron_forward


def rotate_real(x, phases, heads):
    pairs = x.float().reshape(*x.shape[:2], heads, -1, 2)
    a, b = pairs.unbind(-1)
    c, s = phases.unbind(-1)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(2).to(x.dtype)


def shard_model(base, world):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    # Four consecutive logical cores share a Trn2 chip with the default LNC2 layout.
    g = min(world, 4)
    if world % g:
        raise ValueError("Use a multiple of four ranks for multi-chip training")
    mesh = init_device_mesh(
        "neuron", (world // g, g), mesh_dim_names=("replicate", "shard")
    )
    if world == g:
        mesh = mesh["shard"]
    options = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
    )
    for block in base.backbone.blocks:
        fully_shard(block, **options)
    for decoder in base.decoders.values():
        fully_shard(decoder, **options)
    fully_shard(base.surface, **options)
    return fully_shard(base, **options)
