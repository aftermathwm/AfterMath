"""Read portable training clips and sample fixed teacher query tracks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..geometry import prepare
from .objective import targets


class Clips(Dataset):
    def __init__(self, manifest, variant, *, validation=False):
        self.validation = validation
        self.root = Path(manifest).parent
        rows = json.loads(Path(manifest).read_text())
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty JSON list of clips")
        ids = set()
        self.rows = []
        for row in rows:
            if (
                row["domain"] not in ("human", "robot")
                or not isinstance(row["id"], str)
                or not row["id"]
                or row["id"] in ids
            ):
                raise ValueError(
                    "Each clip needs a unique id and a human or robot domain"
                )
            ids.add(row["id"])
            if variant == "joint" or row["domain"] == variant:
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No clips match the {variant} preset")
        if (
            variant == "joint"
            and not validation
            and len({row["domain"] for row in self.rows}) < 2
        ):
            raise ValueError("Joint training requires clips from both domains")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with (
            np.load(self.root / row["observation"], allow_pickle=False) as observation,
            np.load(self.root / row["surfaces"], allow_pickle=False) as action,
            np.load(self.root / row["targets"], allow_pickle=False) as labels,
        ):
            xyz = labels["tracks"]
            vis = labels["visibility"]
            region = labels["query_region"]
            excluded = labels["actor_excluded"]
            indices = labels["source_frame_indices"]
            uv = labels["query_uv"]
            n = len(region)
            if (
                region.shape != (n,)
                or not np.isin(region, (0, 1, 2)).all()
                or uv.shape != (n, 2)
                or xyz.shape != (22, n, 3)
                or xyz.dtype.kind != "f"
                or vis.shape != (22, n)
                or not np.isfinite(vis).all()
                or (vis < 0).any()
                or (vis > 1).any()
                or excluded.shape != (n,)
                or excluded.dtype != bool
                or indices.shape != (22,)
                or indices.dtype.kind not in "iu"
                or np.any(indices[1:] <= indices[:-1])
            ):
                raise ValueError(f"Malformed supervision for {row['id']}")
            valid = (vis[0] > 0) & np.isfinite(xyz[0]).all(-1) & ~excluded
            selected = []
            for label, limit in ((1, 2048), (0, 5000)):
                pool = np.flatnonzero(valid & (region == label))
                seed = hashlib.sha256(f"7:{row['id']}:{label}".encode()).digest()[:8]
                rng = np.random.default_rng(int.from_bytes(seed, "little"))
                selected.append(
                    rng.choice(pool, limit, replace=False)
                    if len(pool) >= limit
                    else pool
                )
            keep = np.concatenate(selected)
            if not len(keep):
                raise ValueError(f"No eligible frame-zero scene queries in {row['id']}")
            scene = {k: observation[k] for k in observation.files if k != "query_uv"}
            scene["query_uv"] = uv[keep]
            inputs, pixels, mean, scale = prepare(scene, action)
            track = torch.from_numpy(((xyz[:, keep] - mean) / scale).astype(np.float32))
            visibility = torch.from_numpy(vis[:, keep].astype(np.float32))
            actor = torch.from_numpy(excluded[keep])
            visibility = torch.where(torch.isfinite(track).all(-1), visibility, 0.0)
            supervision = targets(track, visibility, actor, torch.as_tensor(indices))
        sample = (inputs, torch.from_numpy(pixels), supervision)
        if self.validation:
            return (
                *sample,
                (
                    visibility,
                    torch.from_numpy(region[keep] == 1) & ~actor,
                    torch.tensor(scale),
                ),
            )
        return sample
