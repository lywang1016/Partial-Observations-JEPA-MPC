"""Physical invariants, matched information sets and auxiliary readouts."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from jepa import bayes
from jepa import data as ds
from jepa import world as w
from jepa.checks import check_pairs
from jepa.model import ModelConfig, RecurrentJEPA
from jepa.training import make_batch, physical_losses, predict_anchors


class PlusTests(unittest.TestCase):
    def test_joint_kernel_matches_independent_simulator(self):
        rng = np.random.default_rng(303)
        wall = w.static_map(rng)
        k = bayes.Kernel(wall)
        z = k.initial
        for lo in range(0, len(z), 16384):
            selected = z[lo : lo + 16384]
            idx = np.stack(np.divmod(selected, k.n), axis=1)
            ss = k.s[idx].astype(np.uint8)
            aa = k.a[idx].astype(np.uint8)
            hd = np.where(ss, idx % 4, w.NA).astype(np.uint8)
            block = np.broadcast_to(w.wall_table(wall[None]), (len(aa), 65))
            dst, facing, *_ = w.obstacle_step(block, aa, ss, hd)
            new = np.stack(np.divmod(k.jump[selected], k.n), axis=1)
            np.testing.assert_array_equal(k.a[new], dst)
            np.testing.assert_array_equal(np.where(ss, new % 4, w.NA), facing)
            np.testing.assert_array_equal(k.s[new], ss)
            self.assertFalse(w.overlapping(w.cells(dst, ss)).any())

    def test_prior_and_information(self):
        # Robot in the corner facing outwards, lateral row covered by walls.
        # No other free cell can be seen. Count and area priors remain unchanged.
        wall = np.zeros((8, 8), np.uint8)
        wall[0, 1:3] = 1
        k = bayes.Kernel(wall)
        occ, n, a = k.row(np.array([0]), np.array([w.UP]), np.full((1, 4), 64, int), (0,))
        np.testing.assert_allclose(n[0], [0.5, 0.5])
        np.testing.assert_allclose(a[0], [0.25, 0.375, 0.25, 0.125])
        np.testing.assert_allclose(occ.sum(-1), 2.25, atol=1e-6)
        self.assertEqual(occ[0, 0, 0], 0)
        self.assertFalse(np.any(occ[:, :, 1:3]))

    def test_unordered_and_hidden(self):
        # Same visible footprint from a bar or two singles.
        r = np.array([[35]], np.uint8)
        f = np.array([[w.UP]], np.uint8)
        wall = np.zeros((1, 8, 8), np.uint8)

        def render(anchor, shape):
            cells = w.footprint(np.array([[anchor]], np.uint8), np.array([[shape]], np.uint8))
            seen = w.observe(r, cells, f)
            return w.render(wall, r, seen, f)

        x = render([26, 64], [2, 0])
        np.testing.assert_array_equal(x, render([27, 26], [1, 1]))
        np.testing.assert_array_equal(x, render([26, 56], [2, 2]))
        self.assertEqual(x.shape, (1, 1, 2, 32, 32))
        with self.assertRaises(ValueError):
            w.render(wall, r, np.array([[[26, 27, 27, 64]]]), f)

    def test_bar_reflection_vs_singles(self):
        wall = np.zeros((2, 8, 8), np.uint8)
        wall[:, 3, 3] = 1
        a = np.array([[35, 64], [35, 36]], np.uint8)
        s = np.array([[2, 0], [1, 1]], np.uint8)
        h = np.array([[0, 255], [0, 0]], np.uint8)
        pos, hd, motion, *_ = w.obstacle_step(w.wall_table(wall), a, s, h)
        np.testing.assert_array_equal(w.footprint(pos, s), [[43, 44, 64, 64], [43, 64, 28, 64]])
        np.testing.assert_array_equal(hd, [[1, 255], [1, 0]])
        np.testing.assert_array_equal(hd, motion)

    def test_conflict_hold_and_turn(self):
        wall = np.zeros((3, 8, 8), np.uint8)
        wall[:, 4, 2] = 1
        a = np.array([[8, 10], [8, 11], [8, 10]], np.uint8)
        s = np.array([[2, 1], [2, 1], [2, 1]], np.uint8)
        h = np.array([[3, 2], [3, 2], [3, 2]], np.uint8)
        h[2, 1] = 3
        tr = w.step(
            w.wall_table(wall),
            np.array([35] * 3),
            a,
            s,
            h,
            np.array([2, 4, 2]),
            np.zeros(3, np.uint8),
        )
        np.testing.assert_array_equal(tr.robot, [35, 35, 35])
        np.testing.assert_array_equal(tr.facing, [2, 0, 2])
        # [8,9] -> [9,10], 10 -> 9 is both a destination conflict at
        # 9 and a reverse traversal of edge 9--10. It must cause ONE bounce.
        np.testing.assert_array_equal(tr.conflict, [3, 1, 0])
        np.testing.assert_array_equal(tr.heading, [[2, 3], [2, 3], [3, 3]])
        swap = w.obstacle_step(
            w.wall_table(wall[:1]),
            np.array([[9, 10]], np.uint8),
            np.array([[1, 1]], np.uint8),
            h[:1],
        )
        self.assertEqual(swap[-1].item(), 2)
        np.testing.assert_array_equal(tr.motion, [[4, 4], [4, 4], [3, 3]])
        np.testing.assert_array_equal(tr.anchor, [[8, 10], [8, 11], [9, 11]])

    def test_four_contrasts(self):
        pub = ds.inputs(ds.CHALLENGE)
        gt = ds.labels(ds.CHALLENGE)
        idx = ds.memory_index()
        checks = check_pairs(pub, gt, idx)
        self.assertEqual(tuple(checks), ds.TASKS)

    def test_global_heads_and_padded_labels(self):
        torch.set_num_threads(2)
        pub, gt = ds.inputs("val"), ds.labels("val")
        rows = [
            np.flatnonzero(((gt["shape"] > 0).sum(-1) + (gt["shape"] >= 2).sum(-1)) == i)[0]
            for i in range(1, 5)
        ]
        cfg = ModelConfig(width=48, heads=3, encoder_layers=1, dynamics_layers=1, mlp_ratio=2)
        model = RecurrentJEPA(cfg)
        b = make_batch(pub, gt, rows, (0, 7))
        p = predict_anchors(model, b)
        probs = p.probabilities()
        terms = physical_losses(p.logits, b.labels)
        for key, num in (("area", 4), ("count", 2)):
            self.assertEqual(probs[key].shape, (8, 11, num))
            torch.testing.assert_close(probs[key].sum(-1), torch.ones(8, 11))
            grad = torch.autograd.grad(terms[key], p.states, retain_graph=True)[0]
            self.assertGreater(grad[:, 0].norm().item(), 0)
            self.assertGreater(grad[:, 10].norm().item(), 0)
        self.assertTrue(torch.equal((b.labels["cells"] < 64).sum(-1), b.labels["area"] + 1))
        self.assertTrue((b.labels["heading"][b.labels["cells"] == 64] == -100).all())
        self.assertTrue((b.labels["motion"][::2, 0] == -100).all())


if __name__ == "__main__":
    unittest.main()
