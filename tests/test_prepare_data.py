import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aftermath.training.prepare_data import apply_paper_splits, build, check_teacher
from aftermath.training.recording import recording_regions
from aftermath.video import sample_clip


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

    def test_released_split(self):
        row = {"id": "ssv2_100053"}
        apply_paper_splits([row])
        self.assertEqual(row["domain"], "human")
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["source_frame_indices"], list(range(22)))
        with self.assertRaisesRegex(ValueError, "differs"):
            apply_paper_splits([dict(row, split="val")])
        with self.assertRaisesRegex(ValueError, "Unknown paper clip"):
            apply_paper_splits([{"id": "example"}])

    def test_explicit_video_frames(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (32, 24)
            )
            self.assertTrue(writer.isOpened())
            for i in range(50):
                writer.write(np.full((24, 32, 3), i * 4, dtype=np.uint8))
            writer.release()
            wanted = np.arange(4, 48, 2)
            first, images, times, actual, stamps = sample_clip(path, wanted.tolist())
            np.testing.assert_array_equal(actual, wanted)
            np.testing.assert_allclose(images.mean(axis=(1, 2, 3)), wanted * 4, atol=2)
            np.testing.assert_allclose(first.mean(), wanted[0] * 4, atol=2)
            np.testing.assert_allclose(times, stamps[wanted] - stamps[wanted[0]])
            with self.assertRaisesRegex(ValueError, "frame indices"):
                sample_clip(path, list(range(29, 51)))

    def test_prompted_regions_exclude_actor_overlap(self):
        obj = np.array([[True, True], [False, False]])
        actor = np.array([[True, False], [False, False]])
        row = {"domain": "human", "object_prompts": ["cup"]}
        args = SimpleNamespace(sam_weights=None, teacher_device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = np.zeros((2, 2, 3), dtype=np.uint8)
            with patch(
                "aftermath.training.recording.sam_masks", return_value=[obj, actor]
            ):
                regions = recording_regions(row, root, frame, args, root)
            np.testing.assert_array_equal(regions, [[2, 1], [0, 0]])
            np.testing.assert_array_equal(np.load(root / "regions.npy"), regions)
            with patch(
                "aftermath.training.recording.sam_masks", return_value=[actor, actor]
            ):
                with self.assertRaisesRegex(ValueError, "no visible object pixels"):
                    recording_regions(row, root, frame, args, root)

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
