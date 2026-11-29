"""Build portable AfterMath training or validation datasets from annotated clips or recordings."""

import argparse
import csv
import gzip
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..prepare import observation, surfaces, validate_mesh
from .data import Clips


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def apply_paper_splits(rows):
    """Join local source paths to the released clip IDs, splits and frame selections."""
    requested = {row["id"]: row for row in rows}
    with gzip.open(Path(__file__).with_name("paper_splits.tsv.gz"), "rt") as stream:
        for entry in csv.DictReader(stream, delimiter="\t"):
            row = requested.pop(entry["id"], None)
            if row is None:
                continue
            expected = {
                "domain": entry["domain"],
                "split": entry["split"],
                "source_frame_indices": [
                    int(i) for i in entry["source_frame_indices"].split(",")
                ],
            }
            for field, value in expected.items():
                if field in row and row[field] != value:
                    raise ValueError(
                        f"{entry['id']}: {field} differs from the paper split"
                    )
                row[field] = value
    if requested:
        raise ValueError(f"Unknown paper clip ID: {next(iter(requested))!r}")


def check_teacher(clip, labels):
    """Both archives use the original first-image pixel grid and camera coordinates."""
    uv = clip["query_uv"]
    if not np.array_equal(labels["query_uv"], uv):
        raise ValueError(
            "Teacher queries and input queries must match in order and pixel coordinates"
        )
    frames = np.asarray(labels["source_frame_indices"])
    if (
        frames.shape != (22,)
        or frames.dtype.kind not in "iu"
        or frames[0] < 0
        or (frames[1:] <= frames[:-1]).any()
    ):
        raise ValueError("Provide 22 strictly increasing integer source frame indices")
    if np.asarray(
        clip["source_frame_indices"]
    ).dtype.kind not in "iu" or not np.array_equal(
        frames, clip["source_frame_indices"]
    ):
        raise ValueError("The posed meshes and teacher tracks must use the same frames")
    n = len(uv)
    tracks, vis = labels["tracks"], labels["visibility"]
    if tracks.shape != (22, n, 3) or tracks.dtype.kind != "f" or vis.shape != (22, n):
        raise ValueError("Teacher tracks or visibility have the wrong shape or dtype")
    if not np.isfinite(vis).all() or (vis < 0).any() or (vis > 1).any():
        raise ValueError("Visibility must be finite and between zero and one")
    region, excluded = labels["query_region"], labels["actor_excluded"]
    if (
        region.shape != (n,)
        or region.dtype.kind not in "iu"
        or not np.isin(region, (0, 1, 2)).all()
    ):
        raise ValueError("Expected one background, object, or actor label per query")
    if excluded.dtype != np.bool_ or excluded.shape != (n,):
        raise ValueError("Expected one boolean actor exclusion flag per query")
    eligible = (vis[0] > 0) & np.isfinite(tracks[0]).all(-1) & (region != 2) & ~excluded
    if not eligible.any():
        raise ValueError("No eligible frame-zero scene queries")


def build(args):
    src = args.manifest.resolve()
    rows = json.loads(src.read_text())
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new dataset directory: {output}")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty source manifest")
    ids = set()
    for row in rows:
        uid = row["id"]
        if (
            not isinstance(uid, str)
            or not uid
            or uid in {".", ".."}
            or Path(uid).name != uid
            or uid in ids
        ):
            raise ValueError(f"Unsafe or duplicate clip ID: {uid!r}")
        ids.add(uid)
    if getattr(args, "paper_splits", False):
        apply_paper_splits(rows)
    for row in rows:
        uid = row["id"]
        if row["split"] not in ("train", "val", "test") or row["domain"] not in (
            "human",
            "robot",
        ):
            raise ValueError(f"Unknown split or domain for {uid}")
        if ("video" in row) == ("clip" in row) or (
            "clip" in row and "teacher" not in row
        ):
            raise ValueError(f"{uid} needs a video or a clip and teacher pair")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".aftermath-") as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        manifests = {}
        extracted = []
        for row in rows:
            uid = row["id"]
            folder = stage / uid
            folder.mkdir()
            if "video" in row:
                from .recording import from_recording

                clip, teacher = from_recording(row, src.parent, args, folder)
            else:
                clip = read_npz(src.parent / row["clip"])
                teacher = read_npz(src.parent / row["teacher"])
            check_teacher(clip, teacher)
            if "source_frame_indices" in row and not np.array_equal(
                row["source_frame_indices"], teacher["source_frame_indices"]
            ):
                raise ValueError(
                    f"{uid}: teacher frames differ from the source manifest"
                )
            scene = observation(clip["rgb"], clip["xyz"], clip["query_uv"])
            if args.extract_only:
                validate_mesh(clip)
                np.savez_compressed(folder / "clip.npz", **clip)
                np.savez_compressed(folder / "teacher.npz", **teacher)
                extracted.append(
                    dict(
                        id=uid,
                        domain=row["domain"],
                        split=row["split"],
                        clip=f"{uid}/clip.npz",
                        teacher=f"{uid}/teacher.npz",
                    )
                )
                continue
            action = surfaces(
                clip,
                scene,
                args.mesh_weights,
                args.device,
                surface_points=args.surface_points,
            )
            labels = {
                key: teacher[key]
                for key in (
                    "tracks",
                    "visibility",
                    "query_region",
                    "actor_excluded",
                    "source_frame_indices",
                )
            }
            labels["query_uv"] = scene["query_uv"]
            for key, arrays in [
                ("observation", scene),
                ("surfaces", action),
                ("targets", labels),
            ]:
                np.savez_compressed(folder / (key + ".npz"), **arrays)
            record = dict(
                id=uid,
                domain=row["domain"],
                **{
                    key: f"{uid}/{key}.npz"
                    for key in ("observation", "surfaces", "targets")
                },
            )
            manifests.setdefault(row["split"], []).append(record)
        if args.extract_only:
            (stage / "sources.json").write_text(json.dumps(extracted, indent=2) + "\n")
        for split, items in manifests.items():
            path = stage / (split + ".json")
            path.write_text(json.dumps(items, indent=2) + "\n")
            # Validate every clip through the same reader used by training.
            ds = Clips(path, "joint", validation=True)
            for i in range(len(ds)):
                ds[i]
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--paper-splits",
        action="store_true",
        help="Use the published domain, train/validation split and 22 source frames for each input ID",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="Surface encoder device")
    parser.add_argument("--mesh-weights", type=Path)
    parser.add_argument(
        "--surface-points", type=int, choices=(2048, 81920), default=2048
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Write registered frames, meshes and teacher tracks for later encoding",
    )
    parser.add_argument(
        "--teacher-device", help="Device for upstream camera, hand and tracking models"
    )
    parser.add_argument(
        "--tracker-weights",
        help="TrackEverything checkpoint path or Hub model ID",
        default="katefgroup/TrackEverything",
    )
    parser.add_argument("--depth-weights", type=Path)
    parser.add_argument("--sam-weights", type=Path)
    parser.add_argument("--flow-weights", type=Path)
    parser.add_argument(
        "--tracker-python", help="Python interpreter with TrackEverything installed"
    )
    parser.add_argument("--hawor-root", type=Path)
    parser.add_argument("--hand-python", default=sys.executable)
    parser.add_argument("--grid-stride", type=int, default=4)
    args = parser.parse_args()
    if args.teacher_device is None:
        args.teacher_device = "cpu" if args.device.startswith("neuron") else args.device
    if args.grid_stride < 1:
        parser.error("--grid-stride must be positive")
    build(args)


if __name__ == "__main__":
    main()
