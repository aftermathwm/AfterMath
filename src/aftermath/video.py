"""Decode timestamp-aligned RGB observations."""

import cv2
import numpy as np

from .camera import working_size


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video {path}")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def sample_clip(path, source_frame_indices=None):
    """Use presentation timestamps, including variable-frame-rate phone recordings."""

    video = open_video(path)
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        stamps = []
        while video.grab():
            stamps.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        video.release()
    if len(stamps) < 2:
        raise ValueError("The RGB clip needs at least two decodable frames")
    stamps = np.asarray(stamps)
    if not np.isfinite(stamps).all() or (np.diff(stamps) <= 0).any():
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("No usable frame timing in clip")
        stamps = np.arange(len(stamps)) / fps
    stamps = stamps - stamps[0]
    if source_frame_indices is None:
        times = np.linspace(0, stamps[-1], 22)
        right = np.searchsorted(stamps, times).clip(1, len(stamps) - 1)
        ids = np.where(
            times - stamps[right - 1] <= stamps[right] - times, right - 1, right
        )
    else:
        ids = np.asarray(source_frame_indices)
        if (
            ids.shape != (22,)
            or ids.dtype.kind not in "iu"
            or ids[0] < 0
            or ids[-1] >= len(stamps)
            or (ids[1:] <= ids[:-1]).any()
        ):
            raise ValueError(
                f"Expected 22 increasing frame indices in the {len(stamps)}-frame recording"
            )
        times = stamps[ids] - stamps[ids[0]]
    first = None
    images = []
    video = open_video(path)
    try:
        for t in range(int(ids[-1]) + 1):
            if not video.grab():
                raise ValueError(f"Video stopped decoding at frame {t}")
            if t != ids[len(images)]:
                continue
            ok, bgr = video.retrieve()
            if not ok:
                raise ValueError(f"Could not decode frame {t}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if first is None:
                first = rgb
            im = cv2.resize(rgb, working_size(first), interpolation=cv2.INTER_AREA)
            images.extend([im] * int((ids == t).sum()))
    finally:
        video.release()
    return first, np.stack(images), times, ids, stamps
