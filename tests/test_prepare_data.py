import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aftermath.training.prepare_data import build, check_teacher


class TeacherInputTest(unittest.TestCase):
    def setUp(self):
        self.clip = {
            "source_frame_indices": np.arange(22),
            "query_uv": np.array([[0.0, 1.0], [2.0, 3.0]]),
        }
        self.teacher = dict(
            **self.clip,
            tracks=np.zeros((22, 2, 3), np.float32),
            visibility=np.ones((22, 2)),
            query_region=np.array([0, 1]),
            actor_excluded=np.zeros(2, bool),
        )

    def test_aligned(self):
        check_teacher(self.clip, self.teacher)

    def test_reordered_queries(self):
        with self.assertRaisesRegex(ValueError, "queries"):
            check_teacher(
                self.clip, dict(self.teacher, query_uv=self.clip["query_uv"][::-1])
            )

    def test_other_frames(self):
        with self.assertRaisesRegex(ValueError, "same frames"):
            check_teacher(
                self.clip, dict(self.teacher, source_frame_indices=np.arange(1, 23))
            )

    def test_empty_supervision(self):
        with self.assertRaisesRegex(ValueError, "eligible"):
            check_teacher(
                self.clip, dict(self.teacher, actor_excluded=np.ones(2, bool))
            )

    def test_bad_clip_ids_leave_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                manifest=root / "entries.json", output_dir=root / "packed"
            )
            row = dict(
                domain="human", split="train", clip="input.npz", teacher="teacher.npz"
            )
            for names in (["../escape"], ["duplicate", "duplicate"]):
                args.manifest.write_text(
                    json.dumps([dict(row, id=name) for name in names])
                )
                with self.assertRaisesRegex(ValueError, "clip ID"):
                    build(args)
                self.assertFalse(args.output_dir.exists())

    def test_negative_frames_and_float_regions(self):
        for replacement in (
            dict(source_frame_indices=np.arange(-1, 21)),
            dict(query_region=np.array([0.0, 1.0])),
        ):
            with self.assertRaises(ValueError):
                check_teacher(self.clip, dict(self.teacher, **replacement))
