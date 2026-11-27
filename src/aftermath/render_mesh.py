"""Perspective-correct mesh rasterization in the observation camera."""

import numpy as np
from numba import njit


@njit(cache=True)
def rasterize(camera, scene_z, faces, intrinsics, color, rgb, depth, output_z, valid):
    height, width = depth.shape
    projected = camera @ intrinsics.T
    pixels = projected[:, :2] / projected[:, 2:3]
    light = np.asarray([0.25, -0.4, -0.8817596044274199])
    for triangle in faces:
        a, b, c = triangle
        if min(camera[a, 2], camera[b, 2], camera[c, 2]) <= 1e-6:
            continue
        x0, y0 = pixels[a]
        x1, y1 = pixels[b]
        x2, y2 = pixels[c]
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-12:
            continue
        xmin, xmax = (
            max(0, int(np.ceil(min(x0, x1, x2)))),
            min(width - 1, int(np.floor(max(x0, x1, x2)))),
        )
        ymin, ymax = (
            max(0, int(np.ceil(min(y0, y1, y2)))),
            min(height - 1, int(np.floor(max(y0, y1, y2)))),
        )
        normal = np.cross(camera[b] - camera[a], camera[c] - camera[a])
        shade = 0.35 + 0.65 * abs((normal * light).sum()) / max(
            np.sqrt((normal * normal).sum()), 1e-12
        )
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                wa = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denominator
                wb = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denominator
                wc = 1 - wa - wb
                if min(wa, wb, wc) < -1e-8:
                    continue
                pa, pb, pc = wa / camera[a, 2], wb / camera[b, 2], wc / camera[c, 2]
                inverse_z = pa + pb + pc
                z = 1 / inverse_z
                if z < depth[y, x]:
                    depth[y, x] = z
                    output_z[y, x] = (
                        pa * scene_z[a] + pb * scene_z[b] + pc * scene_z[c]
                    ) / inverse_z
                    valid[y, x] = True
                    rgb[y, x] = (color * shade).astype(np.uint8)


COLORS = np.array([[68, 209, 234], [248, 155, 75]], dtype=float)


def layers(vertices, present, faces, k, height, width):
    depth = np.full((height, width), np.inf, np.float32)
    surface_z = np.zeros_like(depth)
    valid = np.zeros_like(depth, dtype=bool)
    rgb = np.zeros((height, width, 3), np.uint8)
    for slot in np.flatnonzero(present):
        v = np.ascontiguousarray(vertices[slot], dtype=np.float64)
        rasterize(
            v,
            v[:, 2].copy(),
            np.asarray(faces[slot], dtype=np.int64),
            np.ascontiguousarray(k, dtype=np.float64),
            COLORS[slot],
            rgb,
            depth,
            surface_z,
            valid,
        )
    return rgb, surface_z, valid
