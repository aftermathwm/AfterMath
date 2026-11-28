"""Compute teacher tracks in a TrackEverything environment."""

import sys

import numpy as np
import torch


def track(arrays, weights, device):
    from trackeverything.demo_hf import TrackEverything

    tracker = TrackEverything.from_pretrained(weights, device=device)
    with torch.inference_mode():
        out = tracker.infer(**arrays)
    coords = out.query_coords[0].detach().float().cpu().numpy()
    logits = out.query_visibs[0].detach().float().reshape(coords.shape[:2])
    e = out.extrinsics[0].detach().float().cpu().numpy()
    return (coords @ e[:3, :3].T + e[:3, 3]) * float(
        out.norm_factor
    ), logits.sigmoid().cpu().numpy()


if __name__ == "__main__":
    src, dst, weights, device = sys.argv[1:]
    with np.load(src, allow_pickle=False) as arrays:
        tracks, vis = track(arrays, weights, device)
    np.savez(dst, tracks=tracks, visibility=vis)
