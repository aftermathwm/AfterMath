"""RGB depth reconstruction and fixed-camera coordinate conversions."""

import cv2
import numpy as np
import torch


def reconstruct(frames, weights, device, sequence=False):
    from huggingface_hub import hf_hub_download
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera

    weights = weights or hf_hub_download(
        "facebook/VGGT-Omega",
        "vggt_omega_1b_512.pt",
        revision="1041e80fc0e911235d3426b0a3d9a81075111a53",
    )
    model = VGGTOmega()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().to(device)
    images = (
        torch.from_numpy(np.stack(frames))
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        / 255.0
    )

    def predict(images):
        with torch.inference_mode():
            out = model(images)
            e, k = encoding_to_camera(out["pose_enc"], images.shape[-2:])
        return (
            out["depth"][0, ..., 0].float().cpu().numpy(),
            k[0].float().cpu().numpy(),
            e[0].float().cpu().numpy(),
        )

    # Reconstruct the observed scene independently so future scene RGB cannot enter the forecaster.
    first = predict(images[:1])
    return first, predict(images) if sequence else None


def working_size(rgb):
    h, w = rgb.shape[:2]
    return tuple(max(16, 16 * round(v * 512 / max(h, w) / 16)) for v in (w, h))


def scale_k(k, old_size, new_size):
    sx, sy = np.asarray(new_size) / old_size
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]]) @ k


def pointmap(depth, k):
    y, x = np.indices(depth.shape, dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(k).T
    xyz = (rays * depth[..., None]).astype(np.float32)
    xyz[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return xyz


def depth_ratio(depth, reference):
    valid = (depth > 0) & (reference > 0) & np.isfinite(depth) & np.isfinite(reference)
    if valid.sum() < 24:
        raise ValueError("Too little overlapping depth to align the first camera")
    return np.median(depth[valid] / reference[valid])


def fit_hands(images, sequence, first, times, root, hand_python, sam, raft, device):
    import subprocess
    import tempfile
    from pathlib import Path

    from .hand_evidence import masks_and_flow
    from .registration import register

    depth, ks, extrinsics = sequence
    with tempfile.TemporaryDirectory() as directory:
        inp, out = (Path(directory) / name for name in ("frames.npz", "mano.npz"))
        np.savez(inp, images=images, intrinsics=ks)
        subprocess.run(
            [
                hand_python,
                str(Path(__file__).with_name("hawor_worker.py").resolve()),
                str(inp),
                str(out),
                device,
            ],
            cwd=root,
            check=True,
        )
        with np.load(out) as raw:
            vertices, present, faces = (
                raw["vertices"],
                raw["hand_present"],
                raw["faces"],
            )
    fit_size = (576, 320)
    kfit = scale_k(ks, images.shape[1:3][::-1], fit_size)
    depthfit = np.stack(
        [cv2.resize(d, fit_size, interpolation=cv2.INTER_NEAREST) for d in depth]
    )
    masks, flow = masks_and_flow(images, sam, raft, device)
    camera = register(
        vertices, present, faces, kfit, depthfit, masks, flow, times, device
    )
    # The two depth reconstructions have independent scale and camera calibration.
    scale = depth_ratio(first[0][0], depth[0])
    fix = np.linalg.solve(first[1][0], ks[0])
    for t, (pose, occupied) in enumerate(zip(extrinsics, present)):
        world = (camera[t, occupied] - pose[:3, 3]) @ pose[:3, :3]
        camera0 = world @ extrinsics[0, :3, :3].T + extrinsics[0, :3, 3]
        camera[t, occupied] = (camera0 @ fix.T) * scale
    result = {"hand_present": present}
    for slot in np.flatnonzero(present.any(0)):
        result[f"vertices_{slot}"] = camera[:, slot].astype(np.float32)
        result[f"faces_{slot}"] = faces[slot]
    return result
