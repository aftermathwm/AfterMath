"""Forecast a bundled gallery example, or render a saved tracks.npz on CPU."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from aftermath import Aftermath
from aftermath.review import render_gallery, write_viewer
from aftermath.weights import VARIANTS


def run(args, clip, record, variant, output):
    times = np.asarray(record["times_seconds"], dtype=np.float64)
    intrinsics = np.asarray(record["intrinsics"], dtype=np.float64)
    frame_ids = np.asarray(record["source_frame_indices"], dtype=np.int64)
    with (
        np.load(clip / "observation.npz", allow_pickle=False) as scene,
        np.load(clip / "surfaces.npz", allow_pickle=False) as action,
    ):
        pixels = scene["query_uv"]
        if args.tracks:
            with np.load(args.tracks, allow_pickle=False) as saved:
                if not np.array_equal(saved["query_uv"], pixels):
                    raise ValueError("Saved query pixels differ from this gallery clip")
                tracks = saved["tracks"]
        else:
            predictor = Aftermath.from_pretrained(
                args.variant or variant,
                device=args.device,
                checkpoint=args.checkpoint,
                base=args.base,
            )
            tracks = predictor.predict(scene, action)
            del predictor

        if (
            tracks.shape != (22, len(pixels), 3)
            or tracks.dtype.kind != "f"
            or not np.isfinite(tracks).all()
        ):
            raise ValueError(
                "Expected 22 finite XYZ predictions for every object query"
            )
        x, y = np.rint(pixels).astype(int).T
        first = scene["pj_obs"][:, y, x].T * scene["pj_scale"] + scene["pj_mean"]
        if not np.allclose(tracks[0], first, rtol=1e-5, atol=1e-5):
            raise ValueError(
                "Saved frame-zero XYZ differs from this gallery observation"
            )
        frame = np.rint((scene["rgb_obs"].transpose(1, 2, 0) + 1) * 127.5).astype(
            np.uint8
        )
        if not cv2.imwrite(str(output / "frame.png"), frame[:, :, ::-1]):
            raise OSError("Could not write the observed frame")
        np.savez_compressed(
            output / "tracks.npz",
            tracks=tracks,
            query_uv=pixels,
            query_uv_original=pixels,
            times_seconds=times,
            source_frame_indices=frame_ids,
        )
        render_gallery(
            output / "review.mp4",
            frame,
            clip / "reference.mp4",
            times,
            action,
            tracks,
            intrinsics,
        )
    for name in ("observation.npz", "surfaces.npz"):
        shutil.copyfile(clip / name, output / name)
    write_viewer(output)


def main():
    examples = Path(__file__).resolve().parent
    gallery = examples / "gallery"
    records = {
        r["gallery_id"]: r for r in json.loads((gallery / "manifest.json").read_text())
    }
    with (examples / "gallery.tsv").open() as stream:
        variants = {
            r["gallery_id"]: r["variant"]
            for r in csv.DictReader(stream, delimiter="\t")
        }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=sorted(records))
    parser.add_argument(
        "--output-dir", type=Path, help="New or empty directory (default: outputs/CLIP)"
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        help="Render a previous forecast without loading model weights",
    )
    parser.add_argument(
        "--variant", choices=VARIANTS, help="Model variant (default: clip domain)"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--device", default="neuron")
    args = parser.parse_args()
    if args.tracks and any((args.variant, args.checkpoint, args.base)):
        parser.error("Checkpoint and variant options apply only to a new forecast")
    dest = args.output_dir or Path("outputs") / args.clip
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error(f"Choose a new or empty output directory ({dest} already exists)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as tmp:
        output = Path(tmp)
        run(args, gallery / args.clip, records[args.clip], variants[args.clip], output)
        output.rename(dest)
    print(f"Open {dest / 'index.html'} or play {dest / 'review.mp4'}")


if __name__ == "__main__":
    main()
