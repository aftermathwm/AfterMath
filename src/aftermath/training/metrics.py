"""Validation scores for visible object trajectories in first-camera units."""

import torch

NAMES = ("object_ADE", "object_FDE", "MoveF1", "MoveIoU", "TVO", "VVO", "DQS")


def smooth(x):
    return torch.cat(
        ((x[:1] + x[1:2]) / 2, (x[:-2] + x[1:-1] + x[2:]) / 3, (x[-2:-1] + x[-1:]) / 2)
    )


def overlap(p, g):
    pn, gn = p.norm(dim=-1), g.norm(dim=-1)
    cosine = (p * g).sum(-1) / (pn * gn).clamp_min(1e-9)
    return (
        (cosine.clamp_min(0) * pn.minimum(gn)).sum(0)
        / pn.maximum(gn).sum(0).clamp_min(1e-9)
    ).mean()


def scores(pred, reference, visibility, objects, scale):
    """NaN marks a clip ineligible for a particular metric."""
    result = pred.new_full((len(NAMES),), float("nan"))
    error = (pred[1:] - reference[1:]).norm(dim=-1) * scale
    weights = visibility[1:] * objects
    for i, (e, w) in enumerate(((error, weights), (error[-1], weights[-1]))):
        if w.sum() > 0:
            result[i] = (w * e).sum() / w.sum()
    complete = objects & (visibility > 0).all(dim=0)
    if not complete.any():
        return result
    anchor = reference[:1, complete]
    g = smooth((reference[1:, complete] - anchor) * scale)
    p = smooth((pred[1:, complete] - anchor) * scale)
    pg, pp = g.norm(dim=-1).amax(0), p.norm(dim=-1).amax(0)
    moving, predicted = pg >= 0.02, pp >= 0.02
    count = moving.sum() + predicted.sum()
    result[2] = 2 * (moving & predicted).sum() / count if count > 0 else 1.0
    union = pg.maximum(pp).sum()
    result[3] = pg.minimum(pp).sum() / union if union > 1e-9 else 1.0
    if moving.sum() >= 5:
        g, p = g[:, moving], p[:, moving]
        result[4] = overlap(p, g)
        result[5] = overlap(
            torch.diff(p, dim=0, prepend=torch.zeros_like(p[:1])),
            torch.diff(g, dim=0, prepend=torch.zeros_like(g[:1])),
        )
        result[6] = (result[2] * result[4]).sqrt()
    return result
