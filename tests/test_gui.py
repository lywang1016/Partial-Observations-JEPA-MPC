"""Regression checks for the native Recurrent JEPA demo. No trained weights needed."""

from __future__ import annotations

import itertools
import os
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from jepa import data as ds
from jepa import world as w
from lookout.compare import compare
from lookout.engines import Bayes
from lookout.mpc import DISCOUNT, Controls, Graph
from lookout.scenes import (
    FEATURES,
    challenge,
    empty,
    load,
    memory,
    open_scene,
    other,
    pairs,
    save,
    tags,
    training,
)
from lookout.session import Runner
from lookout.world import Scene, State, occupied, random_scene


class Tests(unittest.TestCase):
    def test_search_agrees_with_exhaustive_plans(self):
        rng = np.random.default_rng(542)
        for opt in [
            Controls(1, 0, 0),
            Controls(3, 20, 35),
            Controls(4, 100, 100),
            Controls(3, 37, 0),
        ]:
            s = replace(FEATURES[0][1], goal=28)
            f = State.start(s).sense(s.grid())
            g = Graph(f, s.goal)
            p = rng.random((5, 11, 64)) ** 3
            m = rng.dirichlet(np.ones(5), (5, 11, 64))
            d = g.plan({"occupancy": p, "motion": m}, opt)

            def score(plan):
                b = plan[0]
                credit = cost = 0.0
                pos, face = f.robot, f.face
                for t, a in enumerate(plan, 1):
                    if pos == s.goal:
                        break
                    dst = int(w.NEXT[pos, a])
                    if dst == 64 or dst in s.walls:
                        dst = pos
                    face = face if a == 4 else a
                    swap = p[b, t, pos] * m[b, t, pos, a ^ 1] if pos != dst else 0
                    cost += 1 + opt.risk * min(1.0, p[b, t, dst] + swap)
                    pos = dst
                    if pos != s.goal:
                        z = p[b, t, w.FOV[face, pos] & ~f.wall.ravel().astype(bool)]
                        credit = max(credit, DISCOUNT ** (t - 1) * np.sum(z * (1 - z)))
                return cost + g.d[pos] - opt.explore / 10 * credit

            best = np.full(5, np.inf)
            for plan in itertools.product(range(5), repeat=opt.horizon):
                best[plan[0]] = min(best[plan[0]], score(plan))
            np.testing.assert_allclose(d.cost, best, atol=1e-8)
            self.assertAlmostEqual(score(d.actions[: opt.horizon]), best.min(), places=7)
            if not opt.explore:
                np.testing.assert_allclose(d.cost, d.plain_cost)
                self.assertEqual(d.first, d.plain)

    def test_edge_and_turn(self):
        s = FEATURES[2][1]
        r = Runner(Bayes())
        v = r.run(open_scene(s, Controls()))
        self.assertEqual(v.decision.swap[w.UP], 0)
        a = r.run(v.next_request(w.UP))
        b = r.run(v.next_request(w.WAIT))
        self.assertEqual(a.sensor.robot, b.sensor.robot)
        self.assertNotEqual(a.sensor.face, b.sensor.face)
        self.assertEqual(a.states[-1].objects, b.states[-1].objects)
        self.assertFalse(np.array_equal(a.sensor.image[1], b.sensor.image[1]))
        np.testing.assert_allclose(a.prior["occupancy"], b.prior["occupancy"])

    def test_no_hidden_leak(self):
        s = FEATURES[0][1]
        k = replace(s, objects=((9, 0, 1), (54, 0, 1)))
        a, b = [Runner(Bayes()).run(open_scene(z, Controls())) for z in (s, k)]
        np.testing.assert_array_equal(a.sensor.image, b.sensor.image)
        np.testing.assert_allclose(a.decision.cost, b.decision.cost)
        np.testing.assert_allclose(a.forecast["occupancy"], b.forecast["occupancy"])

    def test_empty_849(self):
        q = open_scene(empty(0), Controls())
        a, b = [Runner(Bayes()).run(x) for x in [q, open_scene(other(q.scene), q.ctrl)]]
        for v in [a, b]:
            self.assertEqual(v.sensor.observed, (64, 64, 64, 64))
            self.assertEqual(v.sensor.robot, 18)
            self.assertFalse(w.FOV[v.sensor.face, 18, 13])
        np.testing.assert_allclose(a.prior["occupancy"], b.prior["occupancy"])
        self.assertNotEqual(a.forecast["occupancy"][0, 13], b.forecast["occupancy"][0, 13])

    def test_twins(self):
        r = Runner(Bayes())
        for k in (0, 128, 256, 511):
            a, b = [open_scene(memory(k, j), Controls()) for j in (0, 1)]
            x, y = [r.run(q) for q in (a, b)]
            np.testing.assert_array_equal(x.sensor.image, y.sensor.image)
            self.assertEqual(a.scene.goal, b.scene.goal)
            self.assertNotEqual(x.states[-1].objects, y.states[-1].objects)
            self.assertFalse(
                np.array_equal(x.forecast["occupancy"][0], y.forecast["occupancy"][0])
            )
            x, y = [r.run(replace(q, forget=True)) for q in (a, b)]
            np.testing.assert_allclose(x.forecast["occupancy"], y.forecast["occupancy"])

    def test_live_cache_back_and_persistence(self):
        r = Runner(Bayes())
        for _, s, _ in FEATURES:
            q = open_scene(s, Controls())
            a = r.run(q)
            x = r.belief
            b = r.run(replace(q, ctrl=Controls(3, 6, 82)))
            self.assertIs(x, r.belief)
            np.testing.assert_allclose(a.forecast["occupancy"][0], b.forecast["occupancy"][0])
            c = r.run(b.next_request())
            np.testing.assert_allclose(b.forecast["occupancy"][1], c.prior["occupancy"])
            with TemporaryDirectory() as d:
                file = save(c.request, "Demo", Path(d))
                restored = load(file)
                old = Runner(Bayes()).run(restored)
                np.testing.assert_array_equal(old.sensor.image, c.sensor.image)
                np.testing.assert_allclose(old.decision.cost, c.decision.cost)
                self.assertEqual(old.request.ctrl, c.request.ctrl)
            again = r.run(q)
            np.testing.assert_allclose(again.decision.cost, a.decision.cost)

    def test_real_jepa_api_with_disposable_parameters(self):
        import torch

        from jepa.model import ModelConfig, RecurrentJEPA
        from lookout.engines import Jepa

        m = ds.manifest()
        torch.set_num_threads(min(3, torch.get_num_threads()))
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as d:
            torch.manual_seed(7)
            cfg = ModelConfig(
                width=48, heads=3, encoder_layers=1, dynamics_layers=1, mlp_ratio=2
            )
            model = RecurrentJEPA(cfg).eval()
            file = Path(d) / "fixture.pt"
            torch.save(
                dict(
                    format="phase2b2d_plus.k1.train.v1",
                    contract=dict(
                        schema=m["schema"],
                        data=m["splits"],
                        model=asdict(cfg),
                        recipe=dict(val_episodes=2048),
                    ),
                    model=model.state_dict(),
                    step=0,
                    best=1.0,
                ),
                file,
            )
            e = Jepa("cpu", file)
            r = Runner(e)
            q = open_scene(memory(1), Controls())
            v = r.run(q)
            seq = torch.as_tensor(
                np.stack([s.sense(q.scene.grid()).image for s in v.states])[None]
            )
            with torch.inference_mode():
                output = model(
                    seq, torch.tensor([q.moves]), torch.as_tensor(v.plan[None])
                ).probabilities()
            for name, x in output.items():
                np.testing.assert_allclose(
                    v.forecast[name],
                    x.numpy().reshape(v.forecast[name].shape),
                    rtol=1e-4,
                    atol=2e-6,
                )
            one = r.run(v.next_request())
            b = Runner(e).run(one.request)
            np.testing.assert_allclose(
                one.forecast["occupancy"], b.forecast["occupancy"], atol=1e-6
            )
            for i in (0, 128, 256, 421):
                z = compare(e, i)
                self.assertEqual(z.scores[0, 1], z.scores[1, 1])
                samp = ds.prefix(ds.inputs(ds.CHALLENGE), pairs()["rows"][i], z.anchor)
                for start in (0, z.start):
                    b = model.online.sequence(
                        torch.as_tensor(samp["images"][:, start:]),
                        torch.tensor(samp["history_actions"][:, start:]),
                    )[:, -1]
                    p = model.imagine(b, torch.tensor(samp["plan"])).probabilities()
                    for j in (0, 1):
                        for key, val in p.items():
                            actual = z.views[j][int(start > 0)].forecast[key]
                            np.testing.assert_allclose(
                                actual,
                                val[j].detach().numpy().reshape(actual.shape),
                                rtol=2e-5,
                                atol=1e-6,
                            )
            root = State.start(q.scene).sense(q.scene.grid())
            long = [root] * 69
            actions = (w.WAIT,) * 68
            z = e.assimilate(None, actions, long)
            with torch.inference_mode():
                actual = model.online.sequence(
                    torch.as_tensor(np.stack([root.image] * 69)[None]), torch.tensor([actions])
                )[:, -1]
                torch.testing.assert_close(z, actual, rtol=1e-4, atol=3e-6)
            for mode in ("suffix", "cold"):
                both = []
                for side in (0, 1):
                    q = open_scene(challenge(421, side), Controls())
                    q = (
                        replace(q, forget=True)
                        if mode == "suffix"
                        else replace(q, since=len(q.moves))
                    )
                    both.append(r.run(q))
                np.testing.assert_array_equal(both[0].sensor.image, both[1].sensor.image)
                np.testing.assert_allclose(both[0].decision.cost, both[1].decision.cost)
                for key in both[0].forecast:
                    np.testing.assert_allclose(both[0].forecast[key], both[1].forecast[key])

    def test_pygame_events(self):
        with (
            patch.dict(os.environ, SDL_VIDEODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1"),
            TemporaryDirectory() as d,
        ):
            import pygame as pg

            from lookout import dialogs, scenes
            from lookout.app import App

            a = App(Bayes(), open_scene(FEATURES[0][1], Controls()), (1600, 1050))

            def click(x, y):
                a.draw((x, y))
                for tp in [pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP]:
                    a.event(pg.event.Event(tp, pos=(x, y), button=1))
                a.collect(True)

            try:
                with (
                    patch.object(scenes, "OUT", Path(d)),
                    patch.object(dialogs, "OUT", Path(d)),
                ):
                    click(923, 162)
                    self.assertEqual(a.h, -1)
                    click(124, 884)
                    self.assertEqual(a.h, 1)
                    frozen = a.runner.belief
                    before = a.view.decision.cost.copy()
                    click(220, 160)
                    self.assertTrue(a.sync)
                    for h in range(1, 11):
                        a.action(("h", h))
                        a.draw((-1, -1))
                    self.assertIs(a.runner.belief, frozen)
                    np.testing.assert_array_equal(a.view.decision.cost, before)
                    click(1000, 165)
                    click(595, 250)
                    self.assertEqual(a.modal, "image")
                    click(1320, 134)
                    click(1317, 648)
                    self.assertEqual(a.view.request.ctrl.explore, 0)
                    click(1160, 34)
                    click(372, 819)
                    self.assertEqual(a.editor.scene.robot, -1)
                    for tool, x, y in [
                        (0, 360, 232),
                        (1, 681, 494),
                        (4, 496, 367),
                        (5, 820, 428),
                        (2, 488, 290),
                    ]:
                        click(974 + 180 * (tool % 2), 266 + 62 * (tool // 2))
                        if tool == 4:
                            click(1080, 590)
                        if tool == 5:
                            click(1201, 590)
                        click(x, y)
                    click(972, 820)
                    self.assertEqual(a.modal, "save")
                    a.event(pg.event.Event(pg.TEXTINPUT, text="Lab scene"))
                    click(1000, 585)
                    self.assertEqual(a.view.request.scene.name, "Lab scene")
                    saved = a.view.request
                    self.assertEqual(len(occupied(saved.scene.objects)), 4)
                    click(1300, 34)
                    click(1196, 120)
                    self.assertEqual(a.view.request.scene.pair, "pair/421/0")
                    click(1230, 97)
                    self.assertEqual(a.modal, "compare")
                    click(1460, 142)
                    self.assertEqual(a.inspect, 10)
                    click(1400, 960)
                    self.assertEqual(a.view.request.scene.pair, "pair/421/1")
                    click(1120, 99)
                    self.assertEqual(a.view.request.frames, 3)
                    click(626, 418)
                    self.assertEqual(a.view.request.frames, 4)
                    click(626, 418)
                    self.assertEqual(a.view.request.frames, 1)
                    self.assertIsNone(a.view.prior)
                    click(1300, 34)
                    click(351, 414)
                    for key in (pg.K_4, pg.K_2, pg.K_1, pg.K_RETURN):
                        a.event(pg.event.Event(pg.KEYDOWN, key=key, mod=0))
                    self.assertEqual(a.page, 5)
                    click(1320, 125)
                    click(982, 29)
                    click(1300, 34)
                    click(350, 812)
                    self.assertEqual(a.cats[a.cat][0], "My scenes")
                    click(1254, 261)
                    self.assertEqual(a.view.request, saved)
                    click(1300, 34)
                    click(350, 771)
                    click(1192, 255)
                    self.assertEqual(a.view.request.scene.probe, 13)
                    click(1055, 96)
                    self.assertTrue(a.view.request.scene.pair.endswith("/1"))
                    click(1537, 32)
                    self.assertEqual(a.modal, "help")
                    a.draw((-1, -1))
            finally:
                a.shutdown()

    def test_all_heldout_images(self):
        pub = ds.inputs(ds.CHALLENGE)
        meta = pairs()
        for i, rows in enumerate(meta["rows"]):
            t = int(meta["anchor"][i])
            sample = ds.prefix(pub, rows, t)
            for j in (0, 1):
                s = challenge(i, j)
                wall = s.grid()
                st = State.start(s)
                images = [st.sense(wall).image]
                for cmd in s.prefix:
                    st = st.advance(wall, cmd)
                    images.append(st.sense(wall).image)
                self.assertTrue(np.array_equal(images, sample["images"][j]), (i, j))
                self.assertTrue(
                    np.array_equal(sample["images"][0, s.cut :], sample["images"][1, s.cut :])
                )

    def test_reference_matches_released_filter(self):
        from jepa import bayes

        pub = ds.inputs(ds.CHALLENGE)
        for i in [0, 128, 256, 421]:
            z = compare(Bayes(), i)
            ref = bayes.reference(pub, pairs()["rows"][i], [z.anchor])
            for j in (0, 1):
                actual = z.views[j][0].forecast
                for key in ref:
                    np.testing.assert_allclose(
                        actual[key],
                        np.broadcast_to(ref[key][j, 0], actual[key].shape),
                        atol=2e-7,
                    )
                for key in ("heading", "motion"):
                    x = actual[key].sum(-1)
                    np.testing.assert_allclose(x[actual["occupancy"] > 0], 1, atol=1e-6)
        self.assertEqual(z.probe, 51)
        self.assertNotIn(51, occupied(z.truth[0][1].objects))
        self.assertIn(51, occupied(z.truth[1][1].objects))
        self.assertEqual(z.scores[0, 1], z.scores[1, 1])

    def test_random_and_handmade(self):
        found = set()
        for i in range(120):
            s = random_scene(i)
            found.add((len(s.objects), len(occupied(s.objects))))
            self.assertEqual(s, random_scene(i))
        self.assertEqual(found, {(1, 1), (1, 2), (2, 2), (2, 3), (2, 4)})
        for o in ((), ((7, 0, 2),), ((56, 1, 3),), ((8, 0, 2), (9, 0, 1)), ((1, 2, 3),)):
            with self.assertRaises(ValueError):
                Scene("Invalid", (9,), 0, 1, 63, o).validate()
        from lookout.editor import Editor

        s = challenge(421)
        e = Editor(open_scene(s, Controls()), State.start(s))
        e.clear()
        e.begin(1, False)
        e.select(1)
        e.begin(61, False)
        e.select(5)
        e.resize(2)
        e.turn(1)
        e.begin(4, False)
        self.assertEqual(e.commit().objects, ((4, 1, 2),))
        e.begin(5, True)
        with self.assertRaises(ValueError):
            e.commit()
        e.undo()
        self.assertEqual(e.commit().prefix, ())
        self.assertFalse(e.commit().pair)

    def test_training_examples(self):
        z = tags()
        for kind in (1, 2, 3):
            rows = np.flatnonzero(z["kind"] == kind)
            for i in (int(rows[0]), int(rows[-1])):
                s = training(i)
                r = Runner(Bayes())
                v = r.run(open_scene(s, Controls()))
                if kind == 3:
                    self.assertTrue(v.states[-1].advance(s.grid(), 4).conflict)
                elif s.cut:
                    a = r.run(replace(v.request, forget=True))
                    b = r.run(replace(open_scene(other(s), Controls()), forget=True))
                    self.assertEqual(a.request.frames, 3)
                    np.testing.assert_allclose(a.decision.cost, b.decision.cost)


if __name__ == "__main__":
    unittest.main()
