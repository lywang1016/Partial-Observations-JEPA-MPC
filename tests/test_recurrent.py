"""Fast CPU regression tests using held-out memory pairs, never optimized as data."""

from __future__ import annotations

import io
import unittest
from dataclasses import replace

import torch
from torch.testing import assert_close

from jepa import data as ds
from jepa.model import ModelConfig, RecurrentJEPA
from jepa.training import (
    brier_by_horizon,
    make_batch,
    physical_losses,
    predict_anchors,
    teacher_targets,
    training_pass,
)


class TestRecurrence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(torch.get_num_threads(), 2))
        cls.pub = ds.inputs(ds.CHALLENGE)
        cls.gt = ds.labels(ds.CHALLENGE)
        pairs = ds.memory_index()
        cls.rows = pairs["rows"][pairs["task"] == 3][0]

    def setUp(self):
        torch.manual_seed(17)
        self.cfg = ModelConfig(
            width=48, heads=3, encoder_layers=1, dynamics_layers=1, mlp_ratio=2
        )
        self.model = RecurrentJEPA(self.cfg)
        self.batch = make_batch(self.pub, self.gt, self.rows, (0, 6))

    def test_encoder_has_one_frame_and_rejects_history_as_channels(self):
        x = self.batch.images
        with self.assertRaises(ValueError):
            self.model.online.encoder(x[:, :5].flatten(1, 2))
        self.assertEqual(self.model.online.encoder(x[:, 0]).shape, (2, 64, 48))
        assert_close(
            self.model.online.encoder(x[:, 0]),
            self.model.online.encoder(x[:, 0].float() / 255),
        )

    @torch.no_grad()
    def test_stream_sequence_and_chunk_agree(self):
        core = self.model.online
        x, a = self.batch.images, self.batch.actions
        full = core.sequence(x, a)
        b = core.observe(x[:, 0])
        for i in range(1, len(x[0])):
            b = core.observe(x[:, i], b, a[:, i - 1])
        assert_close(b, full[:, -1], atol=3e-5, rtol=3e-5)
        head = core.sequence(x[:, :3], a[:, :2])
        tail = core.sequence(x[:, 3:], a[:, 2:], head[:, -1])
        assert_close(torch.cat((head, tail), 1), full, atol=3e-5, rtol=3e-5)
        with self.assertRaises(ValueError):
            core.sequence(x[:, 3:], a[:, 3:], head[:, -1])
        with self.assertRaises(ValueError):
            core.observe(x[:, 0], action=a[:, 0])

    @torch.no_grad()
    def test_plan_does_not_mutate_memory_and_uses_same_predictor(self):
        m = self.model
        root = m.online.observe(self.batch.images[:, 0])
        saved = root.clone()
        plan = self.batch.actions[:, :10]
        direct = m.online.predictor(root, plan[:, 0])
        pred = m.imagine(root, plan)
        assert_close(direct, pred.states[:, 1])
        alt = plan.clone()
        alt[:, 4] = (alt[:, 4] + 1) % 5
        other = m.imagine(root, alt)
        assert_close(saved, root, atol=0, rtol=0)
        assert_close(pred.states[:, :5], other.states[:, :5], atol=0, rtol=0)
        self.assertGreater((pred.states[:, 5] - other.states[:, 5]).abs().max().item(), 1e-5)
        assert_close(m.imagine(root, plan[:, :0]).states[:, 0], saved)

    @torch.no_grad()
    def test_each_anchor_sees_only_its_own_history(self):
        b = self.batch
        x = b.images.clone()
        x[:, 1:] = 255 - x[:, 1:]
        changed = replace(b, images=x)
        pred = predict_anchors(self.model, b)
        alt = predict_anchors(self.model, changed)
        # Row 0 of each episode has t=0. Row 1 has t=6.
        assert_close(pred.states[::2], alt.states[::2], atol=0, rtol=0)
        self.assertGreater((pred.states[1::2] - alt.states[1::2]).abs().max().item(), 1e-5)
        label_free = replace(b, labels={})
        assert_close(predict_anchors(self.model, label_free).states, pred.states)
        assert_close(teacher_targets(self.model, label_free), teacher_targets(self.model, b))

    @torch.no_grad()
    def test_future_is_visible_only_to_causal_teacher(self):
        b = self.batch
        x = b.images.clone()
        x[:, 9:] = 255 - x[:, 9:]
        alt = replace(b, images=x)
        first = training_pass(self.model, b)
        second = training_pass(self.model, alt)
        assert_close(first.forecast.states, second.forecast.states, atol=0, rtol=0)
        for key, value in first.forecast.logits.items():
            assert_close(value, second.forecast.logits[key], atol=0, rtol=0)
        # At anchor 6, teacher targets H1, H2 end before the altered observations.
        assert_close(first.target[1::2, :2], second.target[1::2, :2], atol=0, rtol=0)
        self.assertGreater(
            (first.target[1::2, 2] - second.target[1::2, 2]).abs().max().item(), 1e-5
        )
        # The teacher must remember the two earlier sightings even during identical misses.
        self.assertGreater((first.target[0, 5] - first.target[2, 5]).abs().max().item(), 1e-5)

    @torch.no_grad()
    def test_multiple_roots_match_individual_prefixes_and_final_anchor(self):
        batch = make_batch(self.pub, self.gt, self.rows, (0, 6, 63))
        result = training_pass(self.model, batch)
        self.assertEqual(batch.images.shape[1], 74)
        self.assertEqual(batch.actions.shape[1], 73)
        for j, t in enumerate(batch.anchors):
            record = ds.prefix(self.pub, self.rows, t)
            pred = self.model(
                *(torch.from_numpy(record[k]) for k in ("images", "history_actions", "plan"))
            )
            assert_close(result.forecast.states[j::3], pred.states, atol=5e-5, rtol=5e-5)
            truth = ds.targets(self.pub, self.gt, self.rows, t)
            for key, y in truth.items():
                assert_close(batch.labels[key][j::3], torch.from_numpy(y))
            teacher = self.model.target_sequence(
                batch.images[:, : t + 11], batch.actions[:, : t + 10]
            )
            assert_close(result.target[j::3], teacher[:, t + 1 : t + 11], atol=5e-5, rtol=5e-5)

    def test_burn_in_keeps_state_and_cuts_only_old_gradients(self):
        b = make_batch(self.pub, self.gt, self.rows, (6,))
        images = (b.images.float() / 255).requires_grad_()
        live = replace(b, images=images)
        pred = predict_anchors(self.model, live, burn_in=3)
        with torch.no_grad():
            assert_close(
                pred.states,
                predict_anchors(self.model, live).states,
                atol=3e-5,
                rtol=3e-5,
            )
        grad = torch.autograd.grad(pred.logits["occupancy"].sum(), images)[0]
        self.assertEqual(grad[:, :3].count_nonzero().item(), 0)
        self.assertGreater(grad[:, 3:7].norm().item(), 0)
        self.assertEqual(grad[:, 7:].count_nonzero().item(), 0)

    def test_occupied_ce_and_initial_missing_motion(self):
        batch = self.batch
        pred = predict_anchors(self.model, batch)
        loss = physical_losses(pred.logits, batch.labels)
        gh, gm = torch.autograd.grad(
            loss["heading"] + loss["motion"],
            (pred.logits["heading"], pred.logits["motion"]),
        )
        occ = batch.labels["occupancy"].bool()
        self.assertEqual(gh[~occ].count_nonzero().item(), 0)
        self.assertEqual(gm[~occ].count_nonzero().item(), 0)
        self.assertGreater(gh[occ].norm().item(), 0)
        self.assertEqual(gm[::2, 0].count_nonzero().item(), 0)
        self.assertGreater(gm[1::2, 0].norm().item(), 0)
        zero = dict(pred.logits)
        zero["occupancy"] = torch.zeros_like(zero["occupancy"])
        uniform = pred._replace(logits=zero)
        # 64 independent sigmoids at 0.5 give summed Brier 16.
        assert_close(brier_by_horizon(uniform, batch.labels), torch.full((11,), 16.0))

    def test_teacher_is_independent_frozen_and_saved(self):
        m = self.model.train()
        self.assertFalse(m.teacher.training)
        self.assertFalse(any(p.requires_grad for p in m.teacher.parameters()))
        old = teacher_targets(m, self.batch)
        with torch.no_grad():
            for p in m.online.parameters():
                p.add_(0.01)
        assert_close(old, teacher_targets(m, self.batch), atol=0, rtol=0)
        m.update_teacher(0.8)
        for teacher, online in zip(m.teacher.parameters(), m.online.parameters(), strict=True):
            assert_close(teacher, online - 0.008, atol=5e-7, rtol=1e-5)
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        restored = RecurrentJEPA(self.cfg)
        restored.load_state_dict(torch.load(buf, weights_only=True))
        assert_close(teacher_targets(restored, self.batch), teacher_targets(m, self.batch))

    def test_checkpointed_gradient_equivalence(self):
        b = self.batch
        first = training_pass(self.model, b)
        first.losses["total"].backward()
        expected = {
            n: p.grad.clone() for n, p in self.model.named_parameters() if p.requires_grad
        }
        self.model.zero_grad(set_to_none=True)
        second = training_pass(self.model, b, recompute=True)
        second.losses["total"].backward()
        assert_close(first.losses, second.losses)
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                assert_close(p.grad, expected[name], rtol=1e-4, atol=1e-6)
            else:
                self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
