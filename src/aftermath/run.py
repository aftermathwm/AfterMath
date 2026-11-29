"""Forecast and render from an RGB clip or an observed frame and posed meshes."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import Aftermath
from .camera import depth_ratio, fit_hands, pointmap, reconstruct, scale_k, working_size
from .prepare import observation, surfaces, validate_mesh
from .render_mesh import layers
from .review import mesh_arrays, render, sample_clip
from .weights import VARIANTS


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def first_mesh(hands, k, h, w):
    vertices, faces = mesh_arrays(hands)
    return layers(
        [v[0] if v is not None else None for v in vertices],
        hands["hand_present"][0],
        faces,
        k,
        h,
        w,
    )


def intrinsics(value):
    k = np.asarray(value, dtype=np.float64)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or abs(np.linalg.det(k)) < 1e-9
    ):
        raise ValueError(
            "Expected nonsingular 3x3 camera intrinsics in original-image pixels"
        )
    return k


def supplied_scene(frame, hands, geometry, args):
    h, w = frame.shape[:2]
    data = geometry if geometry is not None else hands
    k = intrinsics(data["intrinsics"]) if "intrinsics" in data else None
    if "xyz" in data or "depth" in data:
        if args.depth_scale is not None:
            raise ValueError(
                "Use --depth-scale only when estimating depth from the frame"
            )
        if k is None:
            raise ValueError(
                "Supply intrinsics with the depth or XYZ to project the review"
            )
        xyz = (
            np.asarray(data["xyz"], np.float32)
            if "xyz" in data
            else pointmap(data["depth"], k)
        )
        if xyz.shape != frame.shape:
            raise ValueError("Geometry must match the supplied image resolution")
    else:
        if (
            hands["hand_present"].any()
            and not hands["hand_present"][0].any()
            and args.depth_scale is None
        ):
            raise ValueError(
                "The frame-zero mesh is absent. Supply --geometry or --depth-scale to align depth with the action."
            )
        first, _ = reconstruct(
            [cv2.resize(frame, working_size(frame), interpolation=cv2.INTER_AREA)],
            args.depth_weights,
            args.preprocess_device,
        )
        depth, estimated_k, _ = first
        if k is None:
            k = scale_k(estimated_k[0], depth.shape[1:][::-1], (w, h))
        depth = cv2.resize(depth[0], (w, h), interpolation=cv2.INTER_NEAREST)
        if args.depth_scale is not None:
            factor = args.depth_scale
        elif hands["hand_present"].any():
            _, mesh_z, _ = first_mesh(hands, k, h, w)
            factor = depth_ratio(mesh_z, depth)
        else:
            factor = 1.0
        xyz = pointmap(depth * factor, k)
    xyz = xyz.copy()
    xyz[~np.isfinite(xyz).all(-1) | (xyz[..., 2] <= 0)] = np.nan
    return xyz, k


def queries(frame, xyz, k, hands, stride, mask_path):
    h, w = frame.shape[:2]
    _, _, hand = first_mesh(hands, scale_k(k, (w, h), (576, 320)), 320, 576)
    allowed = (
        np.isfinite(cv2.resize(xyz, (576, 320), interpolation=cv2.INTER_NEAREST)).all(
            -1
        )
        & ~hand
    )
    if mask_path:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (h, w):
            raise ValueError("Query mask must match the original image")
        allowed &= cv2.resize(mask, (576, 320), interpolation=cv2.INTER_NEAREST) > 0
    y, x = np.mgrid[stride // 2 : 320 : stride, stride // 2 : 576 : stride]
    us = np.stack((x, y), -1)[allowed[y, x]] * [w / 576, h / 320]
    us = us[(us <= [w - 1, h - 1]).all(-1)]
    if not len(us):
        raise ValueError("No visible scene points on the query grid")
    return us


def read_inputs(args):
    if args.video:
        frame, images, times, ids, stamps = sample_clip(args.video)
        first, seq = reconstruct(
            images, args.depth_weights, args.preprocess_device, sequence=True
        )
        print("Fitting hands in the observation camera...", flush=True)
        hands = fit_hands(
            images,
            seq,
            first,
            times,
            args.hawor_root,
            args.hand_python,
            args.sam_weights,
            args.flow_weights,
            args.preprocess_device,
        )
        ds, ks, _ = first
        h, w = frame.shape[:2]
        k = scale_k(ks[0], images.shape[1:3][::-1], (w, h))
        xyz = pointmap(cv2.resize(ds[0], (w, h), interpolation=cv2.INTER_NEAREST), k)
        hands["source_frame_indices"] = ids
    else:
        stamps = None
        frame = load_image(args.frame)
        hands = archive(args.hands)
        validate_mesh(hands)
        if (
            "frame_sha256" in hands
            and str(hands["frame_sha256"])
            != hashlib.sha256(frame.tobytes()).hexdigest()
        ):
            raise ValueError(
                "The saved hand bundle belongs to a different observation frame"
            )
        times = np.asarray(hands.get("times_seconds", np.arange(22) / 8), np.float64)
        if (
            times.shape != (22,)
            or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any()
        ):
            raise ValueError(
                "times_seconds must contain 22 strictly increasing finite timestamps"
            )
        xyz, k = supplied_scene(
            frame, hands, archive(args.geometry) if args.geometry else None, args
        )
    return frame, hands, times, stamps, xyz, k


def run(args, folder):
    if getattr(args, "preprocess_python", None):
        request = {
            key: getattr(args, key)
            for key in (
                "video",
                "frame",
                "hands",
                "geometry",
                "depth_scale",
                "depth_weights",
                "sam_weights",
                "flow_weights",
                "hawor_root",
                "hand_python",
                "preprocess_device",
            )
        }
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            subprocess.run(
                [
                    args.preprocess_python,
                    "-I",
                    "-m",
                    "aftermath.preprocess_worker",
                    tmp,
                ],
                input=json.dumps(request, default=str),
                text=True,
                check=True,
                env=env,
            )
            data = archive(Path(tmp) / "scene.npz")
            frame, times, xyz, k = (
                data[key] for key in ("frame", "times", "xyz", "intrinsics")
            )
            stamps = data.get("stamps")
            hands = archive(Path(tmp) / "hands.npz")
    else:
        frame, hands, times, stamps, xyz, k = read_inputs(args)
    if (
        args.frame
        and "query_uv_original" in hands
        and args.mask is None
        and args.grid_stride is None
    ):
        pixels = hands["query_uv_original"]
    else:
        pixels = queries(frame, xyz, k, hands, args.grid_stride or 24, args.mask)
    scene = observation(frame, xyz, pixels)
    print("Encoding the posed meshes...", flush=True)
    action = surfaces(hands, scene, args.mesh_weights, args.device)
    print("Forecasting tracks...", flush=True)
    model = Aftermath.from_pretrained(
        args.variant, device=args.device, checkpoint=args.checkpoint, base=args.base
    )
    tracks = model.predict(scene, action)
    del model
    if not np.isfinite(tracks).all():
        raise ValueError("The forecast contains nonfinite coordinates")
    if not cv2.imwrite(str(folder / "frame.png"), frame[:, :, ::-1]):
        raise OSError("Could not write frame.png")
    # Only copy fields in the public schema. The bundle can be replayed with frame.png alone.
    bundle = {
        key: hands[key]
        for key in (
            "vertices_0",
            "vertices_1",
            "faces_0",
            "faces_1",
            "hand_present",
            "source_frame_indices",
        )
        if key in hands
    }
    np.savez_compressed(
        folder / "hands.npz",
        **bundle,
        query_uv_original=pixels,
        xyz=xyz,
        intrinsics=k,
        times_seconds=times,
        frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
    )
    np.savez_compressed(folder / "observation.npz", **scene)
    np.savez_compressed(folder / "surfaces.npz", **action)
    np.savez_compressed(
        folder / "tracks.npz",
        tracks=tracks,
        query_uv=scene["query_uv"],
        query_uv_original=pixels,
        times_seconds=times,
    )
    render(folder / "review.mp4", frame, args.video, stamps, times, hands, tracks, k)
    (folder / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Aftermath prediction</title><video controls playsinline preload="metadata" style="max-width:100%;height:auto" src="review.mp4"></video></html>\n'
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video", type=Path, help="Human action RGB clip")
    mode.add_argument("--frame", type=Path, help="Observed RGB frame")
    p.add_argument("--hands", type=Path, help="22 posed meshes registered to --frame")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--variant", choices=VARIANTS, default="human")
    p.add_argument(
        "--geometry",
        type=Path,
        help="Optional frame-aligned intrinsics + xyz or depth NPZ",
    )
    p.add_argument(
        "--depth-scale",
        type=float,
        help="Scale estimated monocular depth to supplied mesh units",
    )
    p.add_argument(
        "--mask",
        type=Path,
        help="Optional frame-zero object mask for the scene query grid",
    )
    p.add_argument(
        "--grid-stride",
        type=int,
        default=None,
        help="Grid spacing in 576 x 320 model pixels",
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--mesh-weights", type=Path)
    p.add_argument("--depth-weights", type=Path)
    p.add_argument("--sam-weights", type=Path)
    p.add_argument("--flow-weights", type=Path)
    p.add_argument(
        "--hawor-root",
        type=Path,
        default=os.getenv("AFTERMATH_HAWOR_ROOT", "weights/HaWoR"),
    )
    p.add_argument(
        "--hand-python",
        default=os.getenv("AFTERMATH_HAND_PYTHON"),
        help="Python with HaWoR dependencies",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--preprocess-python", help="Python from a separate AfterMath video environment"
    )
    p.add_argument(
        "--preprocess-device",
        help="Device for camera reconstruction and hand fitting",
    )
    args = p.parse_args()
    if not args.hand_python:
        args.hand_python = args.preprocess_python or sys.executable
    if not args.preprocess_device:
        args.preprocess_device = (
            "cpu" if args.device.startswith("neuron") else args.device
        )
    if bool(args.frame) != bool(args.hands):
        p.error("--hands is required with --frame and only applies to that mode")
    if args.video and (
        args.variant == "robot" or args.geometry or args.depth_scale is not None
    ):
        p.error("Robot actions and supplied geometry/scale use --frame and --hands")
    if (
        args.video
        and not (args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt").is_file()
    ):
        p.error("Set up the HaWoR assets and specify --hawor-root (see README)")
    if args.depth_scale is not None and (
        not np.isfinite(args.depth_scale) or args.depth_scale <= 0
    ):
        p.error("--depth-scale must be positive and finite")
    if args.grid_stride is not None and not 1 <= args.grid_stride <= 320:
        p.error("--grid-stride must be between 1 and 320")
    if args.video:
        import shutil

        interpreter = shutil.which(args.hand_python)
        if not interpreter:
            p.error("Could not find --hand-python")
        args.hand_python = os.path.abspath(interpreter)
    dest = args.output_dir
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        p.error("Choose an empty or new output directory")
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as tmp:
        run(args, Path(tmp))
        os.rename(tmp, dest)
    print(f"Saved {dest / 'review.mp4'} and replayable inputs in {dest}")


if __name__ == "__main__":
    main()
