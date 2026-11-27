"""Prepare a frame-zero RGB/XYZ observation and a supplied mesh sequence."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .geometry import hierarchy_indices
from .mesh_encoder import MeshEncoder


def observation(rgb, xyz, pixels):
    import cv2

    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or xyz.shape != rgb.shape
        or xyz.dtype.kind != "f"
    ):
        raise ValueError(
            "Expected aligned uint8 RGB and floating-point XYZ arrays with shape (H,W,3)"
        )
    h, w = rgb.shape[:2]
    pixels = np.asarray(pixels)
    if (
        pixels.ndim != 2
        or pixels.shape[1] != 2
        or not len(pixels)
        or not np.isfinite(pixels).all()
        or (pixels < 0).any()
        or (pixels > [w - 1, h - 1]).any()
    ):
        raise ValueError(
            "query_uv must contain valid (x,y) pixels at the input resolution"
        )
    rgb = cv2.resize(rgb, (576, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    xyz = cv2.resize(
        xyz.astype(np.float32), (576, 320), interpolation=cv2.INTER_NEAREST
    )
    valid = np.isfinite(xyz).all(axis=-1)
    if not valid.any():
        raise ValueError("The observed pointmap has no finite XYZ values")
    points = xyz[valid].astype(np.float64)
    points[:, 2] = np.clip(points[:, 2], 1e-6, 80)
    low, high = np.percentile(points[:, 2], [2, 98])
    inliers = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
    if not len(inliers):
        inliers = points
    center = inliers.mean(axis=0)
    scale = np.linalg.norm(inliers - center, axis=-1).max()
    scale = np.float32(scale if scale >= 1e-6 else 1)
    center = center.astype(np.float32)
    normalized = np.zeros_like(xyz)
    normalized[valid] = (xyz[valid] - center) / scale
    pixels = np.clip(pixels * [576 / w, 320 / h], [0, 0], [575, 319]).astype(np.float32)
    x, y = np.rint(pixels).astype(int).T
    if not valid[y, x].all():
        raise ValueError("A query pixel has no observed 3D point")
    return {
        "rgb_obs": (rgb / 127.5 - 1).transpose(2, 0, 1),
        "pj_obs": normalized.transpose(2, 0, 1),
        "pj_mean": center,
        "pj_scale": scale,
        "query_uv": pixels,
    }


def mesh_samples(vertices, faces, slot, count=81920):
    # Sample the same material points throughout the action. Input triangles have outward winding.
    area = np.zeros(len(faces), np.float64)
    for frame in vertices:
        a, b, c = frame[faces].transpose(1, 0, 2)
        area += np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Degenerate mesh surface")
    rng = np.random.default_rng(7 + slot)
    triangles = faces[rng.choice(len(faces), count, p=area / area.sum())]
    u, v = rng.random((2, count))
    root = np.sqrt(u)
    return triangles, np.stack((1 - root, root * (1 - v), root * v), axis=-1)


def validate_mesh(hands):
    present = hands.get("hand_present")
    if present is None or present.shape != (22, 2) or present.dtype != bool:
        raise ValueError("Expected boolean hand_present with shape (22,2)")
    for i in np.flatnonzero(present.any(0)):
        v = hands.get(f"vertices_{i}")
        f = hands.get(f"faces_{i}")
        if (
            v is None
            or v.ndim != 3
            or v.shape[0] != 22
            or v.shape[-1] != 3
            or not np.isfinite(v[present[:, i]]).all()
        ):
            raise ValueError(f"Invalid vertices for occupied slot {i}")
        if (
            f is None
            or f.ndim != 2
            or f.shape[1] != 3
            or not f.size
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= v.shape[1]
        ):
            raise ValueError(f"Invalid faces for occupied slot {i}")
    return present


def surfaces(raw, scene, weights=None, device="cuda", *, surface_points=81920):
    present = validate_mesh(raw)
    result = {
        "hand_present": present,
        "surface_latents": np.zeros((22, 2, 2048, 64), np.float16),
        "surface_anchor_xyz": np.zeros((22, 2, 2048, 3), np.float32),
        "surface_center": np.zeros((22, 2, 3), np.float32),
        "surface_scale": np.ones((22, 2, 1), np.float32),
        "surface_resample_indices": np.zeros((22, 2, 256), np.int16),
        "pj_mean": scene["pj_mean"],
        "pj_scale": scene["pj_scale"],
    }
    encoder = MeshEncoder.from_pretrained(weights, device) if present.any() else None
    for slot in range(2):
        frames = np.flatnonzero(present[:, slot])
        if not len(frames):
            continue
        vertices, faces = raw[f"vertices_{slot}"], raw[f"faces_{slot}"]
        vertices = (vertices[frames].astype(np.float64) - scene["pj_mean"]) / scene[
            "pj_scale"
        ]
        triangles, barycentric = mesh_samples(vertices, faces, slot, surface_points)
        for frame, v in zip(frames, vertices):
            center = (v.max(axis=0) + v.min(axis=0)) / 2
            scale = np.ptp(v, axis=0).max() / 1.96
            if scale <= 0:
                raise ValueError(f"Degenerate mesh in frame {frame}, slot {slot}")
            tri = v[triangles]
            points = ((tri * barycentric[..., None]).sum(axis=1) - center) / scale
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)
            features, anchors, seeds = encoder.encode(
                points.astype(np.float32), normals.astype(np.float32)
            )
            result["surface_latents"][frame, slot] = features
            result["surface_anchor_xyz"][frame, slot] = anchors * scale + center
            result["surface_center"][frame, slot] = center
            result["surface_scale"][frame, slot, 0] = scale
            result["surface_resample_indices"][frame, slot] = seeds
    result["surface_hierarchy_indices"] = (
        hierarchy_indices(
            torch.from_numpy(result["surface_anchor_xyz"]),
            torch.from_numpy(result["surface_resample_indices"]),
            torch.from_numpy(present),
        )
        .numpy()
        .astype(np.int16)
    )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Prepare an Aftermath observation and surface features."
    )
    parser.add_argument(
        "clip",
        type=Path,
        help="NPZ containing frame-zero RGB, camera XYZ, queries and posed meshes",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mesh-weights", type=Path, help="Local TripoSG VAE Safetensors file"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--surface-points",
        type=int,
        choices=(2048, 81920),
        default=81920,
        help="Random mesh samples per pose for the frozen TripoSG encoder",
    )
    args = parser.parse_args()
    with np.load(args.clip, allow_pickle=False) as clip:
        scene = observation(clip["rgb"], clip["xyz"], clip["query_uv"])
        action = surfaces(
            clip,
            scene,
            args.mesh_weights,
            args.device,
            surface_points=args.surface_points,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "observation.npz", **scene)
    np.savez_compressed(args.output_dir / "surfaces.npz", **action)


if __name__ == "__main__":
    main()
