import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .model import Aftermath
from .weights import VARIANTS


def main():
    parser = argparse.ArgumentParser(
        description="Forecast 3D query tracks with Aftermath."
    )
    parser.add_argument("--variant", choices=VARIANTS, default="joint")
    parser.add_argument(
        "--observation", type=Path, required=True, help="Observed scene NPZ"
    )
    parser.add_argument(
        "--surfaces", type=Path, required=True, help="Action surface NPZ"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Output NPZ with tracks and query_uv"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Local Aftermath Safetensors file"
    )
    parser.add_argument("--base", type=Path, help="Local TrackCraft3r Safetensors file")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with (
        np.load(args.observation, allow_pickle=False) as scene,
        np.load(args.surfaces, allow_pickle=False) as surfaces,
    ):
        predictor = Aftermath.from_pretrained(
            args.variant, checkpoint=args.checkpoint, base=args.base, device=args.device
        )
        tracks = predictor.predict(scene, surfaces)
        query_uv = scene["query_uv"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(tracks).all():
        raise ValueError("The forecast contains nonfinite coordinates")
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "tracks.npz"
        np.savez_compressed(staged, tracks=tracks, query_uv=query_uv)
        staged.replace(args.output)
    print(
        f"Saved {tracks.shape[1]} tracks over {tracks.shape[0]} frames to {args.output}"
    )


if __name__ == "__main__":
    main()
