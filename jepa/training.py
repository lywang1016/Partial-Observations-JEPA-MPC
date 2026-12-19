"""K1 training interfaces. Anchors share a causal prefix and an independent teacher pass."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import data as ds
from .model import Forecast, RecurrentJEPA


@dataclass(frozen=True)
class EpisodeBatch:
    # Observed grayscale and visibility only. Includes the local frames for the teacher.
    images: Tensor
    actions: Tensor
    anchors: tuple[int, ...]
    # Row i*A+j is episode i at anchor j. These tensors never enter the two filters.
    labels: dict[str, Tensor]


def make_batch(pub, truth, ids, anchors, device: torch.device | str = "cpu") -> EpisodeBatch:
    """Read chronological episodes from frame zero through last anchor + H10.

    All rows share a sorted set of forecast times. Rollout targets are flattened
    in episode-major order. Pass ids from one split only.
    """
    ts = tuple(index(t) for t in anchors)
    if not ts or tuple(sorted(set(ts))) != ts or ts[0] < 0 or ts[-1] >= ds.ANCHORS:
        raise ValueError("Choose strictly increasing anchor indices in [0,63].")
    rows = np.atleast_1d(np.asarray(ids))
    stop = ts[-1] + ds.HORIZON + 1
    images = ds.frames(pub, rows, 0, stop)
    actions = pub["actions"][rows, : stop - 1].astype(np.int64)
    ys = [ds.targets(pub, truth, rows, t) for t in ts]
    labels = {
        k: torch.as_tensor(np.stack([y[k] for y in ys], axis=1), device=device).flatten(0, 1)
        for k in ys[0]
    }
    return EpisodeBatch(
        torch.as_tensor(images, device=device),
        torch.as_tensor(actions, device=device),
        ts,
        labels,
    )


def predict_anchors(
    model: RecurrentJEPA,
    batch: EpisodeBatch,
    *,
    burn_in: int = 0,
    recompute: bool = False,
) -> Forecast:
    """Predict from past observations plus the logged K1 commands for each rollout.

    Set burn_in=k to rebuild the first k corrected states without gradients.
    The command into frame k is still applied once. Later roots share BPTT.
    """
    ts = batch.anchors
    if not 0 <= burn_in <= ts[0]:
        raise ValueError("Burn-in must end before or at the first anchor.")
    end = ts[-1] + 1
    images = batch.images[:, :end]
    history = batch.actions[:, : end - 1]
    previous = None
    if burn_in:
        # Avoid reusing cached no-grad casts of online parameters in the live pass.
        with (
            torch.no_grad(),
            torch.autocast(device_type=images.device.type, enabled=False),
        ):
            previous = model.online.sequence(images[:, :burn_in], history[:, : burn_in - 1])[
                :, -1
            ]
    corrected = model.online.sequence(
        images[:, burn_in:],
        history[:, max(0, burn_in - 1) :],
        previous,
        recompute=recompute,
    )
    # Select only each root's causal state, even when later real frames exist in this batch.
    roots = torch.stack([corrected[:, t - burn_in] for t in ts], dim=1).flatten(0, 1)
    plans = torch.stack([batch.actions[:, t : t + ds.HORIZON] for t in ts], dim=1).flatten(0, 1)
    if plans.shape[1] != ds.HORIZON:
        raise ValueError("Incomplete H10 plan.")
    return model.imagine(roots, plans, recompute=recompute)


@torch.no_grad()
def teacher_targets(model: RecurrentJEPA, batch: EpisodeBatch) -> Tensor:
    """Causal posterior at each future instant. No teacher forcing of online predictions."""
    stop = batch.anchors[-1] + ds.HORIZON + 1
    if batch.images.shape[1] < stop:
        raise ValueError("The teacher needs all observed frames through H10.")
    corrected = model.target_sequence(batch.images[:, :stop], batch.actions[:, : stop - 1])
    return torch.stack(
        [corrected[:, t + 1 : t + 1 + ds.HORIZON] for t in batch.anchors], dim=1
    ).flatten(0, 1)


@dataclass(frozen=True)
class LossWeights:
    """Starting values for integration checks, subject to tuning on the train/val splits."""

    now: float = 1.0
    future: float = 1.0
    alignment: float = 0.5
    robot: float = 0.2
    static: float = 0.25
    heading: float = 0.25
    motion: float = 0.25
    variance: float = 0.1
    count: float = 0.25
    area: float = 0.25


def _at_occupied(logits: Tensor, cell: Tensor) -> Tensor:
    # Labels choose the supervised output, never a feature or a prediction input.
    by_cell = logits.flatten(2, 3)
    slot = cell.clamp_max(63)[..., None].expand(-1, -1, -1, logits.shape[-1])
    return by_cell.gather(2, slot)


def physical_losses(logits: dict[str, Tensor], labels: dict[str, Tensor]) -> dict[str, Tensor]:
    """Full-map supervision including hidden cells. Average roots and times, sum occupancy cells."""
    occ = labels["occupancy"].float()
    per_map = F.binary_cross_entropy_with_logits(
        logits["occupancy"].float(), occ, reduction="none"
    ).sum(dim=(-2, -1))
    cells = labels["cells"]
    wall = labels["static"][:, None].expand_as(occ).float()
    heading = _at_occupied(logits["heading"].float(), cells)
    motion = _at_occupied(logits["motion"].float(), cells)

    # Fixed expected area, rather than a random microbatch foreground count.
    # Mean pool over known times, sum over valid occupied cells. This preserves
    # relative per-cell weights for short and long bodies across microbatches.
    def conditional(x, y):
        nll = F.cross_entropy(x.flatten(0, 2), y.flatten(), ignore_index=-100, reduction="sum")
        covered = (y != -100).any(-1).sum().clamp_min(1)
        return nll / (2.25 * covered)

    return {
        "count": F.cross_entropy(
            logits["count"].float().flatten(0, 1), labels["count"].flatten()
        ),
        "area": F.cross_entropy(logits["area"].float().flatten(0, 1), labels["area"].flatten()),
        "now": per_map[:, 0].mean(),
        "future": per_map[:, 1:].mean(),
        "robot": F.cross_entropy(
            logits["robot"].float().flatten(0, 1), labels["robot"].flatten()
        ),
        "static": F.binary_cross_entropy_with_logits(logits["static"].float(), wall),
        "heading": conditional(heading, labels["heading"]),
        "motion": conditional(motion, labels["motion"]),
    }


def joint_loss(
    model: RecurrentJEPA,
    prediction: Forecast,
    target: Tensor,
    batch: EpisodeBatch,
    weights: LossWeights = LossWeights(),
) -> dict[str, Tensor]:
    """H0 physical losses and H1..H10 physical + JEPA losses, with a variance floor."""
    states = prediction.states
    if target.shape != states[:, 1:].shape:
        raise ValueError("Teacher targets must cover H1 through H10 only.")
    terms = physical_losses(prediction.logits, batch.labels)
    # Keep the teacher gradient-free even when an external target tensor is supplied.
    projected = model.projector(states[:, 1:]).float()
    shape = (states.shape[-1],)
    terms["alignment"] = F.mse_loss(
        F.layer_norm(projected, shape), F.layer_norm(target.detach().float(), shape)
    )
    # Variation across independent episodes at the same time and cell. A positional
    # embedding alone cannot satisfy this term. Skip for a single-episode batch.
    b = len(batch.images)
    if b > 1:
        roots = states[:, 0].float().unflatten(0, (b, len(batch.anchors)))
        std = (roots.var(dim=0, unbiased=False) + 1e-4).sqrt()
        terms["variance"] = F.relu(0.5 - std).mean()
    else:
        terms["variance"] = states.new_zeros((), dtype=torch.float32)
    terms["total"] = sum(getattr(weights, k) * v for k, v in terms.items())
    return terms


class TrainingPass(NamedTuple):
    forecast: Forecast
    target: Tensor
    losses: dict[str, Tensor]


def training_pass(
    model: RecurrentJEPA,
    batch: EpisodeBatch,
    *,
    burn_in: int = 0,
    recompute: bool = False,
    weights: LossWeights = LossWeights(),
) -> TrainingPass:
    """Run one forward pass. The caller owns backward, optimization and EMA timing."""
    target = teacher_targets(model, batch)
    forecast = predict_anchors(model, batch, burn_in=burn_in, recompute=recompute)
    return TrainingPass(forecast, target, joint_loss(model, forecast, target, batch, weights))


@torch.no_grad()
def brier_by_horizon(prediction: Forecast, labels: dict[str, Tensor]) -> Tensor:
    """[H+1] Brier scores, summed over 64 cells like the exact reference."""
    probs = prediction.logits["occupancy"].float().sigmoid()
    return (probs - labels["occupancy"].float()).square().sum((-1, -2)).mean(0)
