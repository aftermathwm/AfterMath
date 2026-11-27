import unittest

import torch

from aftermath.training.objective import components, denominators, objective, targets


class TrajectorySupervisionTests(unittest.TestCase):
    def test_irregular_time_visibility_and_actor_exclusion(self):
        indices = torch.arange(22, dtype=torch.float32).square()
        t = (21 * indices / indices[-1])[:, None, None]
        motion = t.square() * torch.tensor([0.005, 0.001, 0.003])
        tracks = motion.expand(22, 2, 3).clone()
        visibility = torch.ones(22, 2)
        visibility[7, 0] = 0
        tracks[7, 0] = float("nan")
        sup = targets(tracks, visibility, torch.tensor([False, True]), indices)
        _, (wd, wv, wa), _ = sup
        self.assertTrue((wd[:, 1] == 0).all())
        self.assertTrue((wv[6:8, 0] == 0).all())
        self.assertTrue((wa[5:8, 0] == 0).all())
        velocity = torch.zeros_like(motion)
        velocity[1:] = (motion[1:] - motion[:-1]) / (t[1:] - t[:-1])
        accel = torch.zeros_like(motion)
        accel[2:] = (velocity[2:] - velocity[1:-1]) / ((t[2:] - t[:-2]) / 2)
        predictions = [
            a.expand_as(tracks).clone().requires_grad_()
            for a in (motion, velocity, accel)
        ]
        loss = objective(components(predictions, sup), denominators(sup))
        self.assertLess(loss.item(), 1e-8)
        loss.backward()
        for value in predictions:
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertTrue((value.grad[:, 1] == 0).all())

    def test_accumulation_pools_points_before_division(self):
        rng = torch.Generator().manual_seed(9)
        ref = torch.randn(22, 5, 3, generator=rng)
        pred = torch.randn(3, 22, 5, 3, generator=rng).requires_grad_()
        vis = torch.rand(22, 5, generator=rng)
        vis[5:, :2] = 0
        excluded = torch.zeros(5, dtype=torch.bool)
        time = torch.arange(22)
        full = targets(ref, vis, excluded, time)
        expected = objective(components(pred, full), denominators(full))
        pieces = [slice(0, 2), slice(2, 5)]
        sup = [targets(ref[:, s], vis[:, s], excluded[s], time) for s in pieces]
        counts = sum(denominators(x) for x in sup)
        actual = sum(
            objective(components(pred[:, :, s], x), counts) for s, x in zip(pieces, sup)
        )
        torch.testing.assert_close(actual, expected)
        independent, whole = [
            torch.autograd.grad(v, pred)[0] for v in (actual, expected)
        ]
        torch.testing.assert_close(independent, whole)
