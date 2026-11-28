"""Run the upstream HaWoR network inside its own Python environment."""

import argparse
import hashlib
import inspect
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import torch


def fingerprint(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def legacy_mano():
    # The upstream MANO pickle contains Chumpy objects.
    for name, value in {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
        "unicode": str,
    }.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    if not hasattr(inspect, "getargspec"):
        spec = namedtuple("ArgSpec", "args varargs keywords defaults")

        def getargspec(fn):
            args = inspect.getfullargspec(fn)
            return spec(args.args, args.varargs, args.varkw, args.defaults)

        inspect.getargspec = getargspec


def infer(images, ks, root, device):
    legacy_mano()
    sys.path.insert(0, str(root))
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR
    from lib.models.mano_wrapper import MANO
    from ultralytics import YOLO

    h, w = images.shape[1:3]
    focal = float(np.median(np.sqrt(ks[:, 0, 0] * ks[:, 1, 1])))
    canonical = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    detector_path = root / "weights/external/detector.pt"
    with detector_path.open("rb") as stream:
        if (
            fingerprint(stream)
            != "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033"
        ):
            raise ValueError(
                "Install the WiLoR detector specified in the inference guide"
            )
    detector = YOLO(str(detector_path))
    present = np.zeros((len(images), 2), bool)
    boxes = np.zeros((len(images), 2, 5), np.float32)
    vertices = np.zeros((len(images), 2, 778, 3), np.float32)
    checkpoint = root / "weights/hawor/checkpoints/hawor.ckpt"
    cfg = get_config(str(checkpoint.parent.parent / "model_config.yaml"))
    cfg.defrost()
    cfg.MANO.MODEL_PATH = str(root / "_DATA/data/mano")
    cfg.MANO.DATA_DIR = str(root / "_DATA/data")
    cfg.MANO.MEAN_PARAMS = str(root / "_DATA/data/mano_mean_params.npz")
    cfg.MODEL.BACKBONE.TORCH_COMPILE = 0
    cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS = None
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()
    net = HAWOR(cfg)
    # The published Lightning archive contains legacy OmegaConf objects.
    with checkpoint.open("rb") as stream:
        published = (
            fingerprint(stream)
            == "4d1cc43853c190d6f2c10d9b6295c73109f0faf9ef41ac817a2b31d94b4823f2"
        )
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=not published)
    net.load_state_dict(state.get("state_dict", state), strict=True)
    del state
    net.eval().to(device)
    mano = [
        MANO(
            model_path=str(root / path),
            is_rhand=bool(side),
            use_pca=False,
            flat_hand_mean=False,
        )
        .eval()
        .to(device)
        for side, path in enumerate(
            (
                "_DATA/data_left/mano_left/MANO_LEFT.pkl",
                "_DATA/data/mano/MANO_RIGHT.pkl",
            )
        )
    ]
    if (mano[0].shapedirs[:, 0, :] - mano[1].shapedirs[:, 0, :]).abs().sum() < 1:
        mano[0].shapedirs[:, 0, :] *= -1
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for i, (rgb, k) in enumerate(zip(images, ks)):
            bgr = cv2.warpPerspective(
                rgb[:, :, ::-1], canonical @ np.linalg.inv(k), (w, h)
            )
            path = Path(directory) / f"{i:04}.png"
            if not cv2.imwrite(str(path), bgr):
                raise OSError(f"Could not write {path}")
            paths.append(str(path))
            detections = detector.predict(
                bgr,
                conf=0.2,
                iou=0.5,
                agnostic_nms=True,
                device=str(device),
                verbose=False,
            )[0].boxes
            for side in range(2):
                matches = torch.where(detections.cls == side)[0]
                if len(matches) != 1:
                    continue
                idx = matches[0]
                boxes[i, side, :4] = detections.xyxy[idx].cpu().numpy()
                boxes[i, side, 4] = detections.conf[idx].item()
                present[i, side] = True
        if present.any(1).sum() < 5:
            raise ValueError(
                "Fewer than five poses with an unambiguous left or right hand"
            )
        for side in range(2):
            ids = np.flatnonzero(present[:, side])
            for idx in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
                if not len(idx):
                    continue
                result = net.inference(
                    np.asarray(paths)[idx],
                    boxes[idx, side].copy(),
                    img_focal=focal,
                    img_center=[w / 2, h / 2],
                    device=device,
                    do_flip=side == 0,
                )
                rot = result["pred_rotmat"].to(device)
                if side == 0:
                    flip = torch.diag(rot.new_tensor([-1, 1, 1]))
                    rot = flip @ rot @ flip
                mesh = mano[side](
                    global_orient=rot[:, :1],
                    hand_pose=rot[:, 1:],
                    betas=result["pred_shape"].to(device),
                    transl=result["pred_trans"][:, 0].to(device),
                    pose2rot=False,
                )
                vertices[idx, side] = mesh.vertices.cpu().numpy()
    return {
        "vertices": vertices,
        "hand_present": present,
        "faces": np.stack([m.faces for m in mano]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("device")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data, torch.inference_mode():
        np.savez(
            args.output,
            **infer(
                data["images"],
                data["intrinsics"],
                Path.cwd(),
                torch.device(args.device),
            ),
        )
