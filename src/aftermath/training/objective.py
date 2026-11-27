"""Motion-weighted D/V/A supervision in normalized camera coordinates."""

import torch

SCALES = (0.05852377452281458, 0.011307981970563055, 0.00970277304327858)
NAMES = (
    "displacement",
    "velocity",
    "acceleration",
    "velocity_consistency",
    "acceleration_consistency",
)


def velocity(points, intervals):
    return torch.diff(points, dim=0) / intervals[:, None, None]


def targets(tracks, visibility, excluded, indices):
    indices = indices.double()
    times = ((indices - indices[0]) * 21 / (indices[-1] - indices[0])).float()
    dt = times.diff()
    if not torch.isfinite(dt).all() or not (dt > 0).all():
        raise ValueError("Expected 22 strictly increasing source frame indices")
    midpoint = (dt[:-1] + dt[1:]) / 2
    valid = (visibility > 0) & torch.isfinite(tracks).all(-1)
    safe = torch.where(valid[..., None], tracks, 0.0)
    vis = torch.where(valid, visibility, 0.0)
    step = safe.diff(dim=0)
    motion = torch.sigmoid(5 * (step.norm(dim=-1) / 0.003 - 1))
    wv = vis[1:].minimum(vis[:-1]) * motion * (~excluded)
    wd = wv * valid[:1]
    wa = (
        vis[2:].minimum(vis[1:-1]).minimum(vis[:-2])
        * torch.maximum(motion[1:], motion[:-1])
        * (~excluded)
    )
    v = velocity(safe, dt)
    return (safe, v, velocity(v, midpoint)), (wd, wv, wa), (dt, midpoint)


def components(predictions, supervision):
    """Return numerators; denominators are pooled over the entire optimizer update."""
    pos, v, a = predictions
    (ref, ref_v, ref_a), (wd, wv, wa), (dt, midpoint) = supervision
    anchored = torch.cat((ref[:1], pos[1:]))
    displacement = anchored[1:] - ref[:1]
    terms = (
        (displacement, ref[1:] - ref[:1], wd, SCALES[0]),
        (v[1:], ref_v, wv, SCALES[1]),
        (a[2:], ref_a, wa, SCALES[2]),
        (v[1:], velocity(anchored, dt), wv, SCALES[1]),
        (a[2:], velocity(v[1:], midpoint), wa, SCALES[2]),
    )
    values = []
    for prediction, target, weight, scale in terms:
        residual = (
            torch.where(weight[..., None] > 0, prediction.float(), 0.0)
            - torch.where(weight[..., None] > 0, target, 0.0)
        ) / scale
        values.append((residual.square().mean(-1) * weight).sum())
    return torch.stack(values)


def denominators(supervision):
    d, v, a = supervision[1]
    return torch.stack([w.sum(dtype=torch.float64) for w in (d, v, a, v, a)])


def objective(sums, counts):
    means = sums / counts.to(sums).clamp_min(1e-8)
    return 10 * (means[:3].sum() + 0.1 * means[3:].sum())
