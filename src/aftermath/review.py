"""Read the action timeline and render the local side-by-side review."""

from fractions import Fraction

import av
import cv2
import numpy as np

from .camera import scale_k, working_size
from .render_mesh import layers


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video {path}")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def sample_clip(path):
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
    times = np.linspace(0, stamps[-1], 22)
    right = np.searchsorted(stamps, times).clip(1, len(stamps) - 1)
    ids = np.where(times - stamps[right - 1] <= stamps[right] - times, right - 1, right)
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


def mesh_arrays(hands):
    return (
        [hands.get(f"vertices_{i}") for i in range(2)],
        [hands.get(f"faces_{i}") for i in range(2)],
    )


def project(points, k, size):
    xyz = points @ k.T
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = xyz[..., :2] / xyz[..., 2:]
    good = (
        np.isfinite(uv).all(-1)
        & (xyz[..., 2] > 0)
        & (uv >= 0).all(-1)
        & (uv < np.asarray(size) - 1).all(-1)
    )
    return np.rint(np.where(good[..., None], uv, 0)).astype(int), good


def render(path, frame, video_path, stamps, times, hands, tracks, intrinsics):
    h, w = frame.shape[:2]
    scale = min(640 / w, 480 / h)
    size = tuple(max(2, 2 * round(v * scale / 2)) for v in (w, h))
    ox, oy = (640 - size[0]) // 2, (480 - size[1]) // 2
    k = scale_k(intrinsics, (w, h), size)
    background = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    vertices, faces = mesh_arrays(hands)
    present = hands["hand_present"]
    keys, visible = project(tracks, k, size)
    hue = np.rint(
        169 * (0.75 * keys[0, :, 0] / size[0] + 0.25 * keys[0, :, 1] / size[1])
    ).astype(np.uint8)
    colors = cv2.cvtColor(
        np.stack((hue, np.full_like(hue, 230), np.full_like(hue, 255)), -1)[None],
        cv2.COLOR_HSV2RGB,
    )[0].tolist()
    duration = times[-1] - times[0]
    if stamps is None:
        stamps = np.linspace(times[0], times[-1], max(22, 1 + round(duration * 30)))
    rate = Fraction((len(stamps) - 1) / float(duration)).limit_denominator(1000)
    clock = Fraction(1, 90000)
    video = open_video(video_path) if video_path else None
    try:
        with av.open(str(path), "w", options={"movflags": "+faststart"}) as mux:
            stream = mux.add_stream("libx264", rate=rate)
            stream.width, stream.height = 1280, 576
            stream.time_base = stream.codec_context.time_base = clock
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "20", "preset": "fast"}
            for t in stamps:
                low = min(max(0, int(np.searchsorted(times, t, "right") - 1)), 20)
                a = np.clip((t - times[low]) / (times[low + 1] - times[low]), 0, 1)
                near = low + int(a >= 0.5)
                mesh = [None, None]
                for i in np.flatnonzero(present[near]):
                    v = vertices[i]
                    mesh[i] = (
                        (1 - a) * v[low] + a * v[low + 1]
                        if present[low : low + 2, i].all()
                        else v[near]
                    )
                current, good = project(
                    (1 - a) * tracks[low] + a * tracks[low + 1], k, size
                )
                right = background.copy()
                for i in np.flatnonzero(good):
                    previous = None
                    for j in range(max(0, low - 3), low + 1):
                        point = tuple(keys[j, i]) if visible[j, i] else None
                        if previous is not None and point is not None:
                            cv2.line(right, previous, point, colors[i], 1, cv2.LINE_AA)
                        previous = point
                    end = tuple(current[i])
                    if previous is not None:
                        cv2.line(right, previous, end, colors[i], 1, cv2.LINE_AA)
                    cv2.circle(right, end, 2, colors[i], -1, cv2.LINE_AA)
                overlay, _, mask = layers(
                    mesh, present[near], faces, k, size[1], size[0]
                )
                right[mask] = (0.42 * right[mask] + 0.58 * overlay[mask]).astype(
                    np.uint8
                )
                left = background
                if video:
                    ok, bgr = video.read()
                    if not ok:
                        raise ValueError(
                            "Source recording ended before the review timeline"
                        )
                    left = cv2.resize(
                        bgr[:, :, ::-1], size, interpolation=cv2.INTER_AREA
                    )
                canvas = np.full((576, 1280, 3), (17, 24, 36), np.uint8)
                canvas[40 + oy : 40 + oy + size[1], ox : ox + size[0]] = left
                canvas[40 + oy : 40 + oy + size[1], 640 + ox : 640 + ox + size[0]] = (
                    right
                )
                labels = [
                    (
                        12,
                        26,
                        "Ground truth | original recording" if video else "Input frame",
                    ),
                    (652, 26, "Frame 0 | predicted tracks + supplied mesh"),
                    (
                        12,
                        546,
                        f"{t - times[0]:.2f} s  |  {tracks.shape[1]} grid points",
                    ),
                    (
                        652,
                        546,
                        "Mesh slots: left / first (cyan), right / second (orange)",
                    ),
                ]
                for x, y, label in labels:
                    cv2.putText(
                        canvas,
                        label,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )
                sample = av.VideoFrame.from_ndarray(canvas, format="rgb24")
                sample.pts = round((t - times[0]) / float(clock))
                sample.time_base = clock
                for packet in stream.encode(sample):
                    mux.mux(packet)
            for packet in stream.encode():
                mux.mux(packet)
    finally:
        if video:
            video.release()
