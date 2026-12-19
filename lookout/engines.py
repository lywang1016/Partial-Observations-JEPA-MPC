"""Forecast adapters. A rollout has no side effects on the real recurrent state."""

from __future__ import annotations

import numpy as np

from .world import geometry

KEYS = ("robot", "static", "occupancy", "motion", "heading")


def as_numpy(output):
    result = {
        k: output[k].detach().float().cpu().numpy().reshape(*output[k].shape[:2], 64, -1)
        for k in KEYS
    }
    for k in KEYS[:3]:
        result[k] = result[k][..., 0]
    for k in ("count", "area"):
        result[k] = output[k].detach().float().cpu().numpy()
    if any(not np.isfinite(x).all() for x in result.values()):
        raise FloatingPointError("Non-finite decoder output. Try --fp32.")
    return result


class Jepa:
    def __init__(self, device, checkpoint=None, fp32=False):
        import torch

        from jepa.checkpoint import load_model
        from jepa.data import manifest

        from . import scenes

        path = checkpoint or scenes.PROFILE.run / "best.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Recurrent JEPA checkpoint at {path}. Use --checkpoint PATH or explicitly select --engine bayes."
            )
        self.torch = torch
        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else ("cpu" if device == "auto" else device)
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu to run JEPA.")
        if self.device.type == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.amp = not fp32 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.model, meta = load_model(path, manifest(scenes.DATA), self.device)
        self.title = "Recurrent JEPA"
        self.step = meta["step"]
        self.label = f"Step {meta['step']}    /    {self.device.type.upper()}    /    {'BF16' if self.amp else 'FP32'}"

    def context(self):
        return self.torch.autocast(
            self.device.type, dtype=self.torch.bfloat16, enabled=self.amp
        )

    def assimilate(self, previous, actions, frames):
        # Exactly the real stream. Each continuation includes its incoming command.
        t = self.torch
        with t.inference_mode(), self.context():
            if len(frames) > 64:
                # Saved sessions can outlive an episode. Bound encoder memory in that case.
                z = previous
                offset = int(previous is None)
                for i in range(0, len(frames), 64):
                    block = frames[i : i + 64]
                    a = actions[max(0, i - offset) : i + len(block) - offset]
                    z = self.assimilate(z, a, block)
                return z
            imgs = t.as_tensor(np.stack([f.image for f in frames])[None], device=self.device)
            cmds = t.as_tensor([actions], dtype=t.long, device=self.device)
            if len(frames) == 1:
                return self.model.online.observe(
                    imgs[:, 0], previous, None if previous is None else cmds[:, 0]
                )
            return self.model.online.sequence(imgs, cmds, previous=previous)[:, -1].contiguous()

    def imagine(self, belief, obs, plans):
        t = self.torch
        with t.inference_mode(), self.context():
            cmds = t.as_tensor(plans, dtype=t.long, device=self.device)
            return as_numpy(
                self.model.imagine(belief.expand(len(plans), -1, -1), cmds).probabilities()
            )

    def paired(self, images, history, plans):
        """Independent, fresh sequences with the same API as the frozen evaluator."""
        t = self.torch
        with t.inference_mode(), self.context():
            result = self.model(
                t.as_tensor(images, device=self.device),
                t.as_tensor(history, dtype=t.long, device=self.device),
                t.as_tensor(plans, dtype=t.long, device=self.device),
            )
            return as_numpy(result.probabilities())


class Bayes:
    """Public-history reference. Retain multiplicity when latent paths merge."""

    title = "Bayes reference"
    label = "Public filter    /    CPU    /    JEPA off"

    def __init__(self):
        self._map = None

    def assimilate(self, previous, actions, frames):
        from jepa import bayes as b

        for f in frames:
            if previous is None:
                key = f.wall.tobytes()
                if self._map != key:
                    self.kernel = b.Kernel(f.wall)
                    self._map = key
                k = self.kernel
                z = k.initial
                if f.robot not in f.observed:
                    z = z[(k.bits[z] & b.BITS[f.robot]) == 0]
                # On a restricted custom map some shape groups may be impossible.
                count = np.bincount(k.group[z], minlength=16)
                unit = b.GROUP / np.maximum(count, 1)
                prev = None
            else:
                k, prev, unit, _ = previous
                z = k.jump[prev]
            keep = (k.bits[z] & b.VIEWS[f.face, f.robot]) == b.BITS[list(f.observed)].sum()
            z = z[keep]
            if not len(z):
                raise ValueError("No hypotheses agree with this view.")
            previous = (k, z, unit, None if prev is None else prev[keep])
        return previous

    def imagine(self, belief, obs, plans):
        k, z, unit, prev = belief
        n, h = plans.shape
        dest = geometry(obs.wall)
        rob = np.full((n, h + 1), obs.robot, int)
        prob = unit[k.group[z]]
        prob /= prob.sum()
        group = np.bincount(k.group[z], prob, minlength=16)
        count = np.bincount(k.group_count, group, minlength=3)[1:]
        area = np.bincount(k.group_area, group, minlength=5)[1:]
        occ = np.zeros((h + 1, 64))
        motion = np.zeros((h + 1, 64, 5))
        heading = np.zeros((h + 1, 64, 4))
        for t in range(h + 1):
            if t:
                prev, z = z, k.jump[z]
                rob[:, t] = dest[rob[:, t - 1], plans[:, t - 1]]
            for old, now in (
                (None if prev is None else prev // k.n, z // k.n),
                (None if prev is None else prev % k.n, z % k.n),
            ):
                # Get the per-body motion before merging equal end poses.
                move = (
                    np.full_like(now, 4)
                    if old is None
                    else np.where(k.a[old] == k.a[now], 4, now % 4)
                )
                hist = np.bincount(5 * now + move, prob, minlength=k.n * 5).reshape(k.n, 5)
                mass = hist.sum(axis=1)
                for cell in (k.a, k.tail):
                    occ[t] += np.bincount(cell, mass, minlength=65)[:64]
                    idx = cell.astype(np.int64) * 4 + np.arange(k.n) % 4
                    heading[t] += np.bincount(idx, mass, minlength=65 * 4)[:256].reshape(64, 4)
                    for i in range(5):
                        motion[t, :, i] += np.bincount(cell, hist[:, i], minlength=65)[:64]
        den = np.where(occ > 0, occ, 1)[..., None]

        def repeat(x):
            return np.broadcast_to(x, (n,) + x.shape)

        return dict(
            robot=np.eye(64)[rob],
            static=np.broadcast_to(obs.wall.ravel(), (n, h + 1, 64)),
            occupancy=repeat(np.clip(occ, 0, 1)),
            motion=repeat(motion / den),
            heading=repeat(heading / den),
            count=np.broadcast_to(count, (n, h + 1, 2)),
            area=np.broadcast_to(area, (n, h + 1, 4)),
        )
