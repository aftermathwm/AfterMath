"""Prepare scene geometry and action meshes in the caller's video environment."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .run import read_inputs


def main():
    folder = Path(sys.argv[1])
    args = SimpleNamespace(**json.load(sys.stdin))
    frame, hands, times, stamps, xyz, intrinsics = read_inputs(args)
    scene = dict(frame=frame, times=times, xyz=xyz, intrinsics=intrinsics)
    if stamps is not None:
        scene["stamps"] = stamps
    np.savez(folder / "scene.npz", **scene)
    np.savez(folder / "hands.npz", **hands)


if __name__ == "__main__":
    main()
