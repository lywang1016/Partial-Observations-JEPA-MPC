"""Release checks. Generate both scales once before running the suite."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import evaluate
import generate_data
import train
from jepa import data as ds
from jepa.augment import LABELS
from jepa.fit import Schedule
from jepa.metrics import decoder_rows, print_metrics
from jepa.profiles import BLOCK_MAPS, CURRENT, FULL, check_profile
from jepa.validation import collect, summarize
from lookout import scenes


class ProfileTests(unittest.TestCase):
    def test_profiles_and_resume_contract(self):
        for options, profile, per_epoch, total in [
            ([], FULL, 16384, 98304),
            (["--scale", "current"], CURRENT, 4096, 12288),
        ]:
            args = train.parse_args(options)
            self.assertEqual((args.data, args.run_dir), (profile.data, profile.run))
            recipe, contract = train.training_contract(
                args.data, args, None, train.DEFAULT_MODEL
            )
            schedule = Schedule(recipe, contract["data"]["train"]["episodes"])
            self.assertEqual((schedule.per_epoch, schedule.total), (per_epoch, total))
            resume = train.parse_args([*options, "--resume"])
            same = train.training_contract(
                args.data, resume, {"contract": contract}, train.DEFAULT_MODEL
            )
            self.assertEqual(same, (recipe, contract))
            previous = {"contract": contract}
        with self.assertRaisesRegex(ValueError, "Resume mismatch"):
            train.training_contract(
                FULL.data, train.parse_args(["--resume"]), previous, train.DEFAULT_MODEL
            )
        with self.assertRaisesRegex(ValueError, "Expected the current dataset"):
            check_profile(FULL.data, CURRENT)

    def test_matched_evaluation_and_profiles(self):
        split_ids = []
        for profile in (FULL, CURRENT):
            m = check_profile(profile.data, profile)
            split_ids.append(generate_data.heldout_ids(m))
            totals = np.sum(
                [profile.block_counts(i) for i in range(profile.maps // BLOCK_MAPS)], axis=0
            )
            self.assertEqual(tuple(totals), profile.counts)
            self.assertEqual(m["augmentation"]["episodes"], dict(zip(LABELS, profile.counts)))
            z = ds.provenance(profile.data)
            self.assertEqual(tuple(np.bincount(z["kind"])), profile.counts)
            bars = np.flatnonzero(z["kind"] == 2)
            partners = z["mate"][bars]
            np.testing.assert_array_equal(z["mate"][partners], bars)
            np.testing.assert_array_equal(bars // 8, partners // 8)
        self.assertEqual(*split_ids)

    def test_catalog_switch_does_not_keep_old_offsets(self):
        try:
            for profile in (CURRENT, FULL):
                scenes.configure(profile)
                self.assertEqual(len(scenes.tags()["kind"]), profile.episodes)
                self.assertEqual(len(scenes.demos()["memory"]), 512)
                self.assertEqual(len(scenes.demos()["empty"]), 78)
                self.assertEqual(scenes.challenge(421).probe, 51)
            i = int(np.flatnonzero(scenes.tags()["kind"] == 2)[-1])
            self.assertGreater(i, CURRENT.episodes)
            a = scenes.training(i)
            self.assertEqual(scenes.other(scenes.other(a)), a)
        finally:
            scenes.configure(FULL)


class AccuracyTests(unittest.TestCase):
    @staticmethod
    def group():
        # One real single and one real bar. Perfect predictions apart from a
        # single false positive, one wall cell and one heading, all at H1.
        pub = ds.inputs("val")
        gt = ds.labels("val")
        rows = np.array(
            [np.flatnonzero((gt["shape"] == shape).all(1))[0] for shape in ((1, 0), (2, 0))]
        )
        y = ds.targets(pub, gt, rows, 0)
        pred = {
            "robot": y["robot"],
            "static": np.repeat(y["static"][:, None], 11, axis=1).astype(bool),
            "occupancy": y["occupancy"].astype(float),
            "count": np.eye(2)[y["count"]],
            "area": np.eye(4)[y["area"]],
        }
        for name in ("heading", "motion"):
            p = np.zeros((2, 11, 65), dtype=int)
            np.put_along_axis(p, y["cells"], y[name], axis=-1)
            pred[name] = p[:, :, :64]
        ref = {
            "count": pred["count"][:, 0],
            "area": pred["area"][:, 0],
            "occupancy": pred["occupancy"].copy(),
        }
        free = np.flatnonzero(y["occupancy"][0, 1].ravel() == 0)[0]
        pred["occupancy"][0, 1].flat[free] = 0.5
        pred["static"][0, 1, 0, 0] ^= True
        pos = y["cells"][0, 1, 0]
        pred["heading"][0, 1, pos] = (pred["heading"][0, 1, pos] + 1) % 4
        return summarize(collect(pub, gt, rows, (0,), pred, ref))["groups"]["all"]

    def test_scoring_units_and_missing_motion(self):
        g = self.group()
        self.assertEqual(g["static"][1], 127 / 128)
        self.assertEqual(g["threshold_set_acc"][1], 0.5)
        self.assertAlmostEqual(g["heading_acc"][1], 2 / 3)
        self.assertIsNone(g["motion_acc"][0])
        self.assertEqual(g["motion_acc"][1], 1.0)
        self.assertEqual(g["brier"][1], 0.125)
        rows = decoder_rows("test", g)
        self.assertEqual(len(rows), 7)
        self.assertAlmostEqual(rows[2]["mean_H1_H10"], 0.95)
        self.assertEqual(rows[-1]["H0"], 1.0)

    def test_console_and_downloadable_metrics(self):
        g = self.group()
        out = io.StringIO()
        with redirect_stdout(out):
            print_metrics("test", g)
        for row in decoder_rows("test", g):
            self.assertIn(row["head"], out.getvalue())
        self.assertIn("n/a", out.getvalue())
        report = {
            "checkpoint": {"step": 10},
            "test": {"groups": {"all": g}},
            "preview_episodes": 2,
        }
        with tempfile.TemporaryDirectory() as root:
            dest = evaluate.save(Path(root), report, [{"pair": 0}], {})
            self.assertIn("preview", dest.name)
            with ZipFile(dest) as z:
                reader = csv.DictReader(io.StringIO(z.read("decoder_accuracy.csv").decode()))
                rows = list(reader)
                self.assertEqual(len(rows), 7)
                self.assertEqual(float(rows[2]["H1"]), 0.5)
                self.assertEqual(
                    len(list(csv.DictReader(io.StringIO(z.read("horizons.csv").decode())))), 11
                )
                self.assertEqual(json.loads(z.read("summary.json")), report)
