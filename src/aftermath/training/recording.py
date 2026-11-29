"""Extract teacher supervision and action meshes from a sampled recording."""

import cv2
import numpy as np
import torch

from ..camera import depth_ratio, fit_hands, pointmap, reconstruct, scale_k
from ..hand_evidence import sam_masks
from ..prepare import validate_mesh
from ..video import sample_clip
from .prepare_data import read_npz


def robot_mesh(poses, indices):
    """Skin a rigid-link robot mesh using recorded forward kinematics in camera zero."""
    if not np.array_equal(poses["source_frame_indices"], indices):
        raise ValueError("Robot poses must align with the 22 sampled source frames")
    if "hand_present" in poses:
        validate_mesh(poses)
        return {
            k: v
            for k, v in poses.items()
            if k.startswith(("vertices_", "faces_")) or k == "hand_present"
        }
    rest = poses["link_vertices"]
    link = poses["vertex_link"]
    matrices = poses["link_to_camera0"]
    if (
        rest.ndim != 2
        or rest.shape[1] != 3
        or link.shape != (len(rest),)
        or link.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid rigid-link mesh vertices or link IDs")
    if (
        matrices.ndim != 4
        or matrices.shape[0] != 22
        or matrices.shape[2:] != (4, 4)
        or np.any(link < 0)
        or np.any(link >= matrices.shape[1])
    ):
        raise ValueError("Expected 22 sets of link-to-camera-zero transforms")
    transforms = matrices[:, link]
    vertex = (
        np.einsum("tvij,vj->tvi", transforms[:, :, :3, :3], rest)
        + transforms[:, :, :3, 3]
    )
    present = np.zeros((22, 2), bool)
    present[:, 0] = True
    mesh = dict(
        hand_present=present,
        vertices_0=vertex.astype(np.float32),
        faces_0=poses["faces"],
    )
    validate_mesh(mesh)
    return mesh


def calibrated(path, indices, size):
    a = read_npz(path)
    if not np.array_equal(a["source_frame_indices"], indices):
        raise ValueError(
            "Camera calibration and depth must match sampled source indices"
        )
    d, k, e = a["depth"], a["intrinsics"], a["extrinsics_w2c"]
    if d.ndim != 3 or len(d) != 22 or k.shape != (22, 3, 3) or e.shape != (22, 4, 4):
        raise ValueError(
            "Expected 22 depth maps, intrinsics and world-to-camera matrices"
        )
    if (
        not np.isfinite(k).all()
        or not np.isfinite(e).all()
        or not np.allclose(e[:, 3], [0, 0, 0, 1])
        or np.any(k[:, 0, 0] <= 0)
        or np.any(k[:, 1, 1] <= 0)
        or not np.allclose(k[:, 2], [0, 0, 1])
        or np.any(np.abs(np.linalg.det(k)) < 1e-9)
        or not np.allclose(
            e[:, :3, :3] @ e[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-3
        )
        or not np.allclose(np.linalg.det(e[:, :3, :3]), 1, atol=1e-3)
    ):
        raise ValueError("Invalid calibrated camera matrices")
    intr = scale_k(k, d.shape[1:][::-1], size).astype(np.float32)
    depth = np.stack(
        [
            cv2.resize(v.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
            for v in d
        ]
    )
    seq = (depth, intr, e.astype(np.float32))
    return tuple(v[:1] for v in seq), seq


def recording_regions(row, root, frame, args, folder):
    if "regions" in row:
        if "object_prompts" in row or "actor_prompts" in row:
            raise ValueError("Choose a region map or SAM prompts for the recording")
        return np.load(root / row["regions"], allow_pickle=False)
    objects = row.get("object_prompts")
    actors = row.get(
        "actor_prompts",
        ["hand"] if row["domain"] == "human" else ["robot arm", "gripper"],
    )
    for prompts in (objects, actors):
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(text, str) and text.strip() for text in prompts)
        ):
            raise ValueError(
                "Supply a regions file or nonempty object_prompts and optional actor_prompts"
            )
    masks = sam_masks(
        ((frame, text) for text in [*objects, *actors]),
        args.sam_weights,
        args.teacher_device,
    )
    labels = np.logical_or.reduce(masks[: len(objects)]).astype(np.uint8)
    labels[np.logical_or.reduce(masks[len(objects) :])] = 2
    if not (labels == 1).any():
        raise ValueError(
            "SAM found no visible object pixels after actor exclusion; check the prompts or supply a region map"
        )
    if folder is not None:
        np.save(folder / "regions.npy", labels)
    return labels


def from_recording(row, root, args, folder=None):
    from .track_recording import track

    frame, images, _, indices, stamps = sample_clip(
        root / row["video"], row.get("source_frame_indices")
    )
    if np.any(np.diff(indices) <= 0):
        raise ValueError("The recording must yield 22 distinct source frames")
    if "camera" in row:
        first, seq = calibrated(root / row["camera"], indices, images.shape[1:3][::-1])
    else:
        if row["domain"] == "robot":
            raise ValueError(
                "Robot poses in physical units require calibrated camera depths and poses"
            )
        first, seq = reconstruct(
            images, args.depth_weights, args.teacher_device, sequence=True
        )
    depths, ks, poses = seq
    if poses.shape == (22, 3, 4):
        poses = np.concatenate(
            (poses, np.broadcast_to([0, 0, 0, 1], (22, 1, 4))), axis=1
        ).astype(np.float32)
    if row["domain"] == "human":
        if not args.hawor_root:
            raise ValueError("Human video preparation requires --hawor-root")
        hands = fit_hands(
            images,
            seq,
            first,
            stamps[indices],
            args.hawor_root,
            args.hand_python,
            args.sam_weights,
            args.flow_weights,
            args.teacher_device,
        )
    else:
        hands = robot_mesh(read_npz(root / row["robot"]), indices)
    rgb = images[0]
    xyz = pointmap(first[0][0], first[1][0])
    regions = recording_regions(row, root, frame, args, folder)
    if regions.shape != frame.shape[:2] or not np.isin(regions, (0, 1, 2)).all():
        raise ValueError(
            "Expected a first-frame region image with labels 0, 1, 2 at source resolution"
        )
    regions = cv2.resize(
        regions.astype(np.uint8), rgb.shape[:2][::-1], interpolation=cv2.INTER_NEAREST
    )
    stride = args.grid_stride
    y, x = np.mgrid[
        stride // 2 : rgb.shape[0] : stride, stride // 2 : rgb.shape[1] : stride
    ]
    good = np.isfinite(xyz[y, x]).all(-1) & (depths[0, y, x] > 0)
    y, x = y[good], x[good]
    if not len(x):
        raise ValueError("The query grid contains no valid frame-zero geometry")
    uv = np.column_stack([x, y]).astype(np.float32)
    query = np.column_stack([np.zeros(len(uv), np.float32), uv])
    arrays = dict(
        video=images,
        query_points_2d=query,
        depths=depths,
        intrinsics=ks,
        extrinsics=poses,
    )
    if args.tracker_python:
        import subprocess
        import tempfile
        from pathlib import Path

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "in.npz", Path(work) / "tracks.npz"
            np.savez(src, **arrays)
            subprocess.run(
                [
                    args.tracker_python,
                    str(Path(__file__).with_name("track_recording.py")),
                    str(src),
                    str(dst),
                    str(args.tracker_weights),
                    args.teacher_device,
                ],
                check=True,
            )
            with np.load(dst, allow_pickle=False) as z:
                tracks, visibility = z["tracks"], z["visibility"]
    else:
        tracks, visibility = track(arrays, args.tracker_weights, args.teacher_device)
    # Apply the same calibration and scale registration used for the action mesh.
    fix = np.linalg.solve(first[1][0], ks[0])
    tracks = (tracks @ fix.T) * depth_ratio(first[0][0], depths[0])
    clip = dict(rgb=rgb, xyz=xyz, query_uv=uv, source_frame_indices=indices, **hands)
    labels = dict(
        tracks=tracks.astype(np.float32),
        query_uv=uv,
        visibility=visibility,
        query_region=regions[y, x],
        actor_excluded=regions[y, x] == 2,
        source_frame_indices=indices,
    )
    return clip, labels
