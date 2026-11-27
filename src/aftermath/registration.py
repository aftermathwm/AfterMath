"""Register temporal MANO poses to reconstructed depth using masks and bidirectional flow."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .render_mesh import layers


def project(points, k):
    q = points @ k.T
    return q[..., :2] / q[..., 2:]


def support(mask, valid, depth):
    interior = cv2.erode((mask & valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    good = np.isfinite(depth) & (depth > 0)
    safe = np.where(good, depth, 0).astype(np.float32)
    spread = cv2.dilate(safe, np.ones((3, 3), np.uint8)) - cv2.erode(
        safe, np.ones((3, 3), np.uint8)
    )
    return interior & good & (spread < 0.10 * np.maximum(depth, 1e-6))


def surface(vertices, present, faces, k):
    _, depth, valid = layers(vertices, present, faces, k, 320, 576)
    return depth, valid


def sample_np(image, uv, nearest=False):
    shape = uv.shape[:-1]
    result = cv2.remap(
        image.astype(np.float32),
        uv[..., 0].reshape(-1, 1).astype(np.float32),
        uv[..., 1].reshape(-1, 1).astype(np.float32),
        cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return result.reshape(shape + image.shape[2:])


def initial_scale(d):
    yy, xx = np.mgrid[:320, :576]
    partition = (yy // 4 + xx // 4) % 2 == 0
    ratios = []
    for t in range(22):
        z, v = surface(d["vertices"][t], d["present"][t], d["faces"], d["k"][t])
        m = support(d["masks"][t], v, d["depth"][t]) & (z > 0)
        fit = m & partition
        held = m & ~partition
        if m.sum() >= 64 and fit.sum() >= 24 and held.sum() >= 24:
            ratios.append(float(np.median(d["depth"][t][fit] / z[fit])))
    if len(ratios) < 5:
        raise ValueError(
            f"Only {len(ratios)} poses have reliable hand/depth overlap. Five are needed to align the hand."
        )
    return float(np.median(ratios))


def material_points(d):
    # Triangle centroids identify exactly the same material locations over time.
    points = []
    for slot in range(d["vertices"].shape[1]):
        faces = d["faces"][slot]
        points.append(d["vertices"][:, slot, faces].mean(axis=2))
    points = np.stack(points, axis=1)
    points[~d["present"]] = [0.0, 0.0, 0.5]
    return points


def observations(d, points, flow):
    n = points.shape[2]
    uv = np.zeros((*points.shape[:-1], 2), np.float32)
    visible = np.zeros(points.shape[:-1], bool)
    depth_good = np.zeros_like(visible)
    for t in range(22):
        z, v = surface(d["vertices"][t], d["present"][t], d["faces"], d["k"][t])
        allowed = support(d["masks"][t], v, d["depth"][t])
        uv[t] = project(points[t], d["k"][t])
        zz = sample_np(z, uv[t])
        inside = (
            (uv[t, ..., 0] >= 1)
            & (uv[t, ..., 0] < 575)
            & (uv[t, ..., 1] >= 1)
            & (uv[t, ..., 1] < 319)
        )
        # Tolerance compensates finite raster resolution at triangle centroids.
        visible[t] = (
            inside
            & d["present"][t, :, None]
            & (points[t, ..., 2] > 0)
            & (zz > 0)
            & (
                np.abs(zz - points[t, ..., 2])
                < 0.008 * np.maximum(points[t, ..., 2], 1e-5)
            )
        )
        visible[t] &= sample_np(d["masks"][t], uv[t], True) > 0.5
        depth_good[t] = visible[t] & (sample_np(allowed, uv[t], True) > 0.5)
    target = np.zeros((21, *points.shape[1:-1], 2), np.float32)
    flow_good = np.zeros_like(visible[:-1])
    for t in range(21):
        target[t] = sample_np(flow["forward"][t], uv[t])
        endpoint = uv[t] + target[t]
        flow_good[t] = (
            visible[t]
            & visible[t + 1]
            & (sample_np(flow["valid"][t], uv[t], True) > 0.5)
        )
        flow_good[t] &= sample_np(d["masks"][t + 1], endpoint, True) > 0.5
        flow_good[t] &= np.isfinite(target[t]).all(-1)
    fit = (np.arange(n) % 3) != 0
    if depth_good.sum() <= 200 or flow_good.sum() <= 50:
        raise ValueError(
            "Insufficient visible hand/depth or optical-flow correspondences for registration."
        )
    return {
        "native_uv": uv,
        "depth_good": depth_good,
        "flow_good": flow_good,
        "flow_target": target,
        "fit_partition": fit,
    }


def robust(x):
    return torch.sqrt(1 + x * x) - 1


def average(x, mask):
    # Equal weight to every nonempty frame/hand instead of large silhouettes.
    count = mask.sum(-1)
    means = (x * mask).sum(-1) / count.clamp_min(1)
    return means[count > 0].mean() if bool((count > 0).any()) else x.sum() * 0


class Problem:
    def __init__(self, d, points, obs, scale, device):
        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        self.points = tensor(points * scale)
        self.k = tensor(d["k"])
        self.native = tensor(obs["native_uv"])
        self.root = tensor(np.maximum(np.median(points[..., 2], axis=2) * scale, 0.01))
        self.present = tensor(d["present"])
        self.depth = tensor(d["depth"])[:, None]
        distances = []
        for m in d["masks"]:
            distances.append(
                cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            )
        self.distance = tensor(distances)[:, None]
        self.distance[
            ~self.depth.new_tensor(d["masks"].any((1, 2)), dtype=torch.bool)
        ] = 0
        self.depth_mask = tensor(obs["depth_good"] & obs["fit_partition"])
        self.flow_mask = tensor(obs["flow_good"] & obs["fit_partition"])
        self.flow_target = tensor(obs["flow_target"])
        self.prior_mask = tensor(obs["depth_good"])
        self.bounds = tensor([24.0, 24.0, 0.2])
        self.dt = tensor(np.diff(d["ids"]) / np.diff(d["ids"]).mean())[:, None, None]
        self.smooth_mask = self.present[2:] * self.present[1:-1] * self.present[:-2]

    def coordinates(self, raw):
        q = torch.tanh(raw) * self.bounds * self.present[..., None]
        delta = torch.stack(
            [
                q[..., 0] * self.root / self.k[:, None, 0, 0],
                q[..., 1] * self.root / self.k[:, None, 1, 1],
                q[..., 2] * self.root,
            ],
            -1,
        )
        xyz = self.points + delta[:, :, None]
        homogeneous = torch.einsum("thnj,tij->thni", xyz, self.k)
        uv = homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(0.001)
        return q, delta, xyz, uv

    def sample(self, field, uv):
        grid = uv / uv.new_tensor([575.0, 319.0]) * 2 - 1
        shape = uv.shape[:-1]
        return F.grid_sample(
            field,
            grid.reshape(22, 1, -1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(shape)

    def loss(self, raw):
        q, _delta, xyz, uv = self.coordinates(raw)
        target = self.sample(self.depth, uv).clamp_min(0.001)
        depth = average(robust((xyz[..., 2] - target) / target / 0.03), self.depth_mask)
        discrepancy = uv[1:] - uv[:-1] - self.flow_target
        flow = average(robust(discrepancy / 2.0).mean(-1), self.flow_mask)
        projection = average(
            robust((uv - self.native) / 12.0).mean(-1), self.prior_mask
        )
        mask = average(
            robust(torch.relu(self.sample(self.distance, uv) - 2) / 5), self.depth_mask
        )
        prior = (
            ((q / q.new_tensor([12.0, 12.0, 0.1])) ** 2).sum()
            / self.present.sum().clamp_min(1)
            / 3
        )
        velocity = (q[1:] - q[:-1]) / self.dt
        smooth = ((velocity[1:] - velocity[:-1]) / q.new_tensor([4.0, 4.0, 0.03])) ** 2
        smooth = (
            (smooth * self.smooth_mask[..., None]).sum()
            / self.smooth_mask.sum().clamp_min(1)
            / 3
        )
        total = (
            depth
            + 0.5 * flow
            + 0.15 * projection
            + 0.2 * mask
            + 0.05 * prior
            + 0.1 * smooth
        )
        return total


def register(vertices, present, faces, intrinsics, depth, masks, flow, times, device):
    d = {
        "vertices": vertices,
        "present": present,
        "faces": faces,
        "k": intrinsics,
        "depth": depth,
        "masks": masks,
        "ids": times,
    }
    scale = initial_scale(d)
    points = material_points(d)
    obs = observations(d, points, flow)
    problem = Problem(d, points, obs, scale, device)
    raw = torch.zeros((*present.shape, 3), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=0.025)
    best_loss = float("inf")
    for i in range(301):
        optimizer.zero_grad()
        loss = problem.loss(raw)
        value = loss.item()
        if not np.isfinite(value):
            raise ValueError("Nonfinite hand registration loss")
        if value < best_loss:
            best_loss = value
            best = raw.detach().clone()
        if i < 300:
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        offsets = problem.coordinates(best)[1].cpu().numpy()
    result = vertices * scale + offsets[:, :, None]
    result[~present] = 0
    return result
