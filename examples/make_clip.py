"""Generate a synthetic camera observation and moving mesh for the quickstart."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    y, x = np.mgrid[:160, :288]
    rgb = np.stack((60 + x // 3, 100 + y // 3, np.full_like(x, 140)), axis=-1).astype(
        np.uint8
    )
    xyz = np.stack(((x - 144) / 240, (y - 80) / 240, np.ones_like(x)), axis=-1).astype(
        np.float32
    )
    # An outward-facing cube travels across a textured plane in the camera frame.
    cube = (
        np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=np.float32,
        )
        * 0.035
    )
    centers = np.stack(
        (np.linspace(-0.12, 0.12, 22), np.zeros(22), np.full(22, 0.95)), axis=1
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    present = np.zeros((22, 2), bool)
    present[:, 0] = True
    query_uv = np.stack((x[10::20, 10::20], y[10::20, 10::20]), axis=-1).reshape(-1, 2)
    with args.output.open("wb") as stream:
        np.savez_compressed(
            stream,
            rgb=rgb,
            xyz=xyz,
            query_uv=query_uv,
            hand_present=present,
            vertices_0=(cube[None] + centers[:, None]).astype(np.float32),
            faces_0=faces,
        )


if __name__ == "__main__":
    main()
