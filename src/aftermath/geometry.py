"""Observed scene and surface geometry."""

import numpy as np
import torch


def hierarchy_indices(anchor_xyz, final_indices, hand_present):
    """Extend the 256 sampled anchors by deterministic farthest-point sampling."""
    xyz = anchor_xyz.detach().cpu().numpy()
    seeds = final_indices.detach().cpu().numpy()
    present = hand_present.detach().cpu().numpy()
    if xyz.shape != (*present.shape, 2048, 3) or seeds.shape != (*present.shape, 256):
        raise ValueError("Invalid hierarchical spatial inputs")
    if seeds.dtype.kind not in "iu" or present.dtype != np.bool_:
        raise ValueError(
            "Spatial indices must be integers and presence must be boolean"
        )
    result = np.zeros((*present.shape, 1024), dtype=np.int64)
    if not present.any():
        return torch.from_numpy(result)
    points = xyz[present].astype(np.float32)
    selected = seeds[present].astype(np.int64)
    if (
        not np.isfinite(points).all()
        or selected.min() < 0
        or selected.max() >= 2048
        or any(len(np.unique(row)) != 256 for row in selected)
    ):
        raise ValueError(
            "Present hands need finite anchors and 256 unique in-range FPS indices"
        )
    count = len(points)
    rows = np.arange(count)
    minimum = np.full((count, 2048), np.inf, dtype=np.float32)
    used = np.zeros((count, 2048), dtype=bool)
    expanded = np.empty((count, 1024), dtype=np.int64)
    for step in range(1024):
        index = (
            selected[:, step]
            if step < 256
            else np.where(used, -1, minimum).argmax(axis=1)
        )
        expanded[:, step] = index
        used[rows, index] = True
        delta = points - points[rows, index][:, None, :]
        minimum = np.minimum(minimum, np.einsum("nkd,nkd->nk", delta, delta))
    result[present] = expanded
    return torch.from_numpy(result)


def prepare(observation, surfaces):
    """Validate one normalized observation and its matching surface archive."""

    def array(data, key, shape, kinds="f"):
        if key not in data:
            raise ValueError(f"Missing input field {key}")
        value = np.asarray(data[key])
        if value.shape != shape or value.dtype.kind not in kinds:
            raise ValueError(f"{key} must have shape {shape} and dtype kind {kinds}")
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite values in {key}")
        return value

    rgb = array(observation, "rgb_obs", (3, 320, 576))
    if rgb.min() < -1.00001 or rgb.max() > 1.00001:
        raise ValueError("rgb_obs must be in [-1, 1]")
    xyz = array(observation, "pj_obs", rgb.shape)
    mean = array(observation, "pj_mean", (3,)).astype(np.float32)
    scale = float(array(observation, "pj_scale", ()))
    if scale <= 0:
        raise ValueError("pj_scale must be positive")
    for name, value in (("pj_mean", mean), ("pj_scale", scale)):
        if not np.allclose(
            array(surfaces, name, np.shape(value)), value, rtol=1e-6, atol=1e-7
        ):
            raise ValueError(f"Observation and surfaces disagree on {name}")
    has_camera = "w2c_lastobs" in observation or "w2c_lastobs" in surfaces
    if has_camera and not np.allclose(
        array(observation, "w2c_lastobs", (4, 4)),
        array(surfaces, "w2c_lastobs", (4, 4)),
        rtol=1e-6,
        atol=1e-7,
    ):
        raise ValueError("Observation and surfaces use different reference cameras")
    pixels = np.asarray(observation["query_uv"])
    if (
        pixels.ndim != 2
        or pixels.shape[1] != 2
        or not len(pixels)
        or pixels.dtype.kind not in "fiu"
        or not np.isfinite(pixels).all()
    ):
        raise ValueError("query_uv must contain finite (x, y) pixel coordinates")
    if (pixels < 0).any() or (pixels > [575, 319]).any():
        raise ValueError("query_uv is outside the 576 by 320 observation")
    present = torch.from_numpy(array(surfaces, "hand_present", (22, 2), "b"))
    features = torch.from_numpy(array(surfaces, "surface_latents", (22, 2, 2048, 64)))
    anchors = torch.from_numpy(array(surfaces, "surface_anchor_xyz", (22, 2, 2048, 3)))
    centers = torch.from_numpy(array(surfaces, "surface_center", (22, 2, 3)))
    scales = torch.from_numpy(array(surfaces, "surface_scale", (22, 2, 1)))
    if np.any(scales.numpy() <= 0):
        raise ValueError("surface_scale must be positive")
    seeds = torch.from_numpy(
        array(surfaces, "surface_resample_indices", (22, 2, 256), "iu")
    )
    if "surface_hierarchy_indices" in surfaces:
        nested = array(surfaces, "surface_hierarchy_indices", (22, 2, 1024), "iu")
        occupied = nested[present.numpy()]
        if (
            np.any(occupied >= 2048)
            or np.any(occupied < 0)
            or np.any(np.diff(np.sort(occupied, axis=1).astype(np.int64), axis=1) == 0)
            or not np.array_equal(occupied[:, :256], seeds.numpy()[present.numpy()])
        ):
            raise ValueError("Invalid cached surface hierarchy")
        hierarchy = torch.from_numpy(nested.astype(np.int64, copy=False))
    else:
        hierarchy = hierarchy_indices(anchors, seeds, present)
    scene = [
        torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))[None, :, None]
        for frame in (rgb, xyz)
    ]
    return (
        (*scene, features, anchors, centers, scales, hierarchy, present),
        np.rint(pixels).astype(np.int64),
        mean,
        scale,
    )
