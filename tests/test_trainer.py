"""Fast regression checks for scheduling, loss accumulation, validation and resumption."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch.testing import assert_close

import train
from jepa import data as ds
from jepa.fit import (
    DEFAULT_WEIGHTS,
    Plan,
    Recipe,
    Schedule,
    backward_micro,
    build_optimizer,
    smaller,
    update,
)
from jepa.model import ModelConfig, RecurrentJEPA
from jepa.validation import evaluate, reference, validation_blocks

CPU = torch.device("cpu")
CFG = ModelConfig(width=24, heads=3, encoder_layers=1, dynamics_layers=1, mlp_ratio=2)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.pub = ds.inputs("val")
        cls.gt = ds.labels("val")

    def setUp(self):
        torch.manual_seed(343)
        self.model = RecurrentJEPA(CFG)

    def test_epoch_and_schedule(self):
        sched = Schedule(Recipe(), 131072)
        self.assertEqual((sched.per_epoch, sched.total), (4096, 12288))
        for epoch in (0, 1):
            batches = [sched.batch(epoch * sched.per_epoch + i) for i in range(sched.per_epoch)]
            rows = np.concatenate([r for r, t in batches])
            np.testing.assert_array_equal(np.sort(rows), np.arange(131072))
            anchors = np.array([t for r, t in batches])
            np.testing.assert_equal(anchors // 16, np.tile(np.arange(4), (sched.per_epoch, 1)))
        for i in (0, 4095, 4096, 8213):
            a, t1 = sched.batch(i)
            b, t2 = Schedule(Recipe(), 131072).batch(i)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(t1, t2)
        self.assertLess(sched.coefficients(1)[0], sched.coefficients(512)[0])
        self.assertAlmostEqual(sched.coefficients(sched.total)[0], 1e-5)

    def test_gradient_partition_and_padding(self):
        m = self.model

        def grads(size):
            m.zero_grad(set_to_none=True)
            losses = []
            for i in range(0, 4, size):
                out = backward_micro(
                    m,
                    self.pub,
                    self.gt,
                    np.arange(i, i + size),
                    (0, 3, 5, 7),
                    CPU,
                    False,
                    False,
                    4 // size,
                    DEFAULT_WEIGHTS,
                )
                losses.append(out["total"])
            return sum(losses), torch.cat(
                [p.grad.flatten() for p in m.parameters() if p.requires_grad]
            )

        large, grad1 = grads(4)
        small, grad2 = grads(2)
        assert_close(large, small, atol=3e-5, rtol=2e-5)
        self.assertLess(float((grad1 - grad2).norm() / grad1.norm()), 2e-5)

    def test_validation_control_matches_public_prefix(self):
        ids = np.array([0, 1])
        x = reference(self.pub, ids, (0, 29))
        np.testing.assert_allclose(
            x["occupancy"].sum(-1),
            np.broadcast_to((x["area"] @ np.arange(1, 5))[..., None], (2, 2, 11)),
            atol=1e-6,
        )
        for t in (0, 29):
            y = (
                ds.targets(self.pub, self.gt, ids, t)["occupancy"]
                .astype(bool)
                .reshape(2, 11, 64)
            )
            self.assertTrue((x["occupancy"][:, int(t > 0)][y] > 0).all())

    def test_validation_is_partition_invariant(self):
        m = self.model
        blocks = list(validation_blocks(self.pub, 16))
        self.assertEqual(len(np.unique(np.concatenate([r for r, t in blocks]))), 16)
        vals = [evaluate(m, self.pub, self.gt, 16, CPU, False, micro) for micro in [1, 2]]
        self.assertTrue(m.training)
        self.assertFalse(m.teacher.training)
        self.assertAlmostEqual(vals[0]["score"], vals[1]["score"], places=5)
        for key, g in vals[0]["groups"].items():
            other = vals[1]["groups"][key]
            self.assertEqual(g["roots"], other["roots"])
            for metric in ("brier", "oracle", "distance", "reset5_brier"):
                if metric in g:
                    np.testing.assert_allclose(g[metric], other[metric], atol=3e-5)
        self.assertEqual(vals[0]["groups"]["all"]["roots"], 128)

    def test_oom_plan_and_nonfinite_protection(self):
        self.assertEqual(smaller(Plan(16, False)), Plan(16, True))
        self.assertEqual(smaller(Plan(16, True)), Plan(8, True))
        self.assertIsNone(smaller(Plan(2, True)))
        m = self.model
        opt = build_optimizer(m, CPU, 1e-4)
        before = {n: v.clone() for n, v in m.state_dict().items()}
        with (
            patch(
                "jepa.fit.backward_micro",
                return_value={"total": torch.tensor(float("nan"))},
            ),
            self.assertRaises(FloatingPointError),
        ):
            update(
                m,
                opt,
                self.pub,
                self.gt,
                [0, 1],
                (0, 1),
                CPU,
                False,
                Plan(2, False),
                1e-4,
                0.99,
            )
        self.assertEqual(len(opt.state), 0)
        assert_close(m.state_dict(), before, atol=0, rtol=0)

    def test_resume_logs_schedule_optimizer_and_teacher(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            split = Path(tmp) / "split"
            direct = Path(tmp) / "direct"

            def go(folder, stop, *opts):
                args = train.parse_args(
                    [
                        "--run-dir",
                        str(folder),
                        "--device",
                        "cpu",
                        "--threads",
                        "2",
                        "--micro",
                        "2",
                        "--stop-after",
                        str(stop),
                        *opts,
                    ]
                )
                return train.run(args, cfg=CFG)

            fresh = [
                "--episodes-per-update",
                "2",
                "--val-episodes",
                "2",
                "--val-every",
                "1",
            ]
            self.assertEqual(go(split, 1, *fresh), 1)
            with self.assertRaises(ValueError):
                go(split, 2, *fresh)
            with self.assertRaises(ValueError):
                go(split, 2, "--resume", "--epochs", "7")
            with (split / "updates.jsonl").open("a") as f:
                f.write('{"step": 2}\n{"partial"')
            self.assertEqual(go(split, 2, "--resume"), 2)
            self.assertEqual(go(direct, 2, *fresh), 2)
            a, b = [
                torch.load(p / "last.pt", map_location="cpu", weights_only=True)
                for p in (split, direct)
            ]
            self.assertEqual(a["contract"], b["contract"])
            for k in ("model", "optimizer", "torch_rng", "best"):
                assert_close(a[k], b[k], atol=0, rtol=0)
            best = torch.load(split / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(a["best"]["step"], best["step"])
            with ZipFile(split / "metrics.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(json.loads(z.read("progress.json"))["step"], 2)
                self.assertFalse(any(f.endswith(".pt") for f in z.namelist()))
            self.assertEqual(
                [
                    json.loads(row)["step"]
                    for row in (split / "updates.jsonl").read_text().splitlines()
                ],
                [1, 2],
            )


if __name__ == "__main__":
    unittest.main()
