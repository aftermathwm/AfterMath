import importlib.util
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("av", "cv2", "numba", "scipy")),
    "gallery rendering requires the review extra",
)
class GalleryReplayTest(unittest.TestCase):
    def test_render_saved_tracks(self):
        import av

        examples = Path(__file__).resolve().parents[1] / "examples"
        uid = "ood_human_01"
        gallery = examples / "gallery"
        record = next(
            row
            for row in json.loads((gallery / "manifest.json").read_text())
            if row["gallery_id"] == uid
        )
        with np.load(gallery / uid / "observation.npz") as scene:
            uv = scene["query_uv"]
            x, y = np.rint(uv).astype(int).T
            first = scene["pj_obs"][:, y, x].T * scene["pj_scale"] + scene["pj_mean"]
        tracks = np.repeat(first[None], 22, axis=0)
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "tracks.npz"
            out = Path(tmp) / "review"
            np.savez(saved, tracks=tracks, query_uv=uv)
            argv = [
                "run_gallery.py",
                uid,
                "--tracks",
                str(saved),
                "--output-dir",
                str(out),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch(
                    "aftermath.Aftermath.from_pretrained", side_effect=AssertionError
                ),
            ):
                runpy.run_path(str(examples / "run_gallery.py"), run_name="__main__")
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {
                    "frame.png",
                    "surfaces.npz",
                    "observation.npz",
                    "tracks.npz",
                    "review.mp4",
                    "index.html",
                },
            )
            with av.open(str(out / "review.mp4")) as video:
                times = [frame.time for frame in video.decode(video=0)]
            np.testing.assert_allclose(
                times, record["times_seconds"], atol=2e-5, rtol=0
            )
            with np.load(out / "tracks.npz") as result:
                np.testing.assert_array_equal(result["tracks"], tracks)
                np.testing.assert_array_equal(
                    result["source_frame_indices"], record["source_frame_indices"]
                )
            argv[1] = "ood_human_02"
            argv[-1] = str(Path(tmp) / "wrong")
            with (
                patch.object(sys, "argv", argv),
                self.assertRaisesRegex(ValueError, "differ"),
            ):
                runpy.run_path(str(examples / "run_gallery.py"), run_name="__main__")
            self.assertFalse(Path(argv[-1]).exists())
