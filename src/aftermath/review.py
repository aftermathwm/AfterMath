"""Read the action timeline and render the local side-by-side review."""

from fractions import Fraction

import av
import cv2
import numpy as np

from .camera import scale_k
from .render_mesh import COLORS, layers
from .video import open_video
from .video import sample_clip as sample_clip  # noqa: PLC0414 (public re-export)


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
    vertices, faces = mesh_arrays(hands)
    present = hands["hand_present"]

    def overlay_at(low, near, a, k, size):
        mesh = [None, None]
        for i in np.flatnonzero(present[near]):
            v = vertices[i]
            mesh[i] = (
                (1 - a) * v[low] + a * v[low + 1]
                if present[low : low + 2, i].all()
                else v[near]
            )
        overlay, _, mask = layers(mesh, present[near], faces, k, size[1], size[0])
        return overlay, mask

    render_review(
        path,
        frame,
        video_path,
        stamps,
        times,
        tracks,
        intrinsics,
        overlay_at,
        "supplied mesh",
    )


def render_gallery(path, frame, recording, times, action, tracks, intrinsics):
    """Show the 22 recorded frames alongside the forecast and its encoded action."""
    points = (
        action["surface_anchor_xyz"].astype(np.float32) * action["pj_scale"]
        + action["pj_mean"]
    )
    present = action["hand_present"]

    def overlay_at(low, near, a, k, size):
        # Surface tokens are sampled independently at each pose.
        labels = np.zeros(size[::-1], np.uint8)
        for slot in np.flatnonzero(present[near]):
            uv, visible = project(points[near, slot], k, size)
            x, y = uv[visible].T
            labels[y, x] = slot + 1
        labels = cv2.dilate(labels, np.ones((3, 3), np.uint8))
        return palette[labels], labels != 0

    palette = np.vstack(([0, 0, 0], COLORS)).astype(np.uint8)
    render_review(
        path,
        frame,
        recording,
        times,
        times,
        tracks,
        intrinsics,
        overlay_at,
        "action surface points",
    )


def render_review(
    path, frame, video_path, stamps, times, tracks, intrinsics, overlay_at, action_label
):
    h, w = frame.shape[:2]
    scale = min(640 / w, 480 / h)
    size = tuple(max(2, 2 * round(v * scale / 2)) for v in (w, h))
    ox, oy = (640 - size[0]) // 2, (480 - size[1]) // 2
    k = scale_k(intrinsics, (w, h), size)
    background = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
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
                overlay, mask = overlay_at(low, near, a, k, size)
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
                    (652, 26, f"Frame 0 | predicted tracks + {action_label}"),
                    (
                        12,
                        546,
                        f"{t - times[0]:.2f} s  |  {tracks.shape[1]} grid points",
                    ),
                    (
                        652,
                        546,
                        "Action slots: left / first (cyan), right / second (orange)",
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


def write_viewer(folder):
    (folder / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Aftermath prediction</title><video controls playsinline preload="metadata" style="max-width:100%;height:auto" src="review.mp4"></video></html>\n'
    )
