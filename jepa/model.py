"""Recurrent JEPA on a fixed grid of 64 spatial tokens.

Only the online filter receives live observations. A rollout is a pure function
of a supplied belief and a plan. Teacher states are built separately in training.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

SIDE = 8
CELLS = SIDE * SIDE
ACTIONS = 5


@dataclass(frozen=True)
class ModelConfig:
    width: int = 384
    heads: int = 6
    encoder_layers: int = 6
    dynamics_layers: int = 6
    mlp_ratio: int = 4

    def __post_init__(self):
        if (
            min(
                self.width,
                self.heads,
                self.encoder_layers,
                self.dynamics_layers,
                self.mlp_ratio,
            )
            < 1
        ):
            raise ValueError("All model dimensions must be positive.")
        if self.width % self.heads:
            raise ValueError("Width must be divisible by the number of heads.")


def _spatial(x: Tensor) -> Tensor:
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[-1], SIDE, SIDE)


def _tokens(x: Tensor) -> Tensor:
    return x.flatten(2).transpose(1, 2)


def _run(module, recompute: bool, *args):
    # No dropout, stochastic depth or mutable running statistics in the model.
    if recompute and torch.is_grad_enabled():
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=False)
    return module(*args)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out(x.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    """Pre-LN attention block with optional local mixing and action modulation."""

    def __init__(self, cfg: ModelConfig, local: bool = False):
        super().__init__()
        d = cfg.width
        hidden = cfg.mlp_ratio * d
        self.norm = nn.LayerNorm(d)
        self.attention = Attention(cfg)
        self.local = nn.Conv2d(d, d, 3, padding=1) if local else None
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d)
        )

    def forward(self, x: Tensor, film: Tensor | None = None) -> Tensor:
        v = self.norm(x)
        if film is not None:
            scale, shift = film.unbind(1)
            v = v * (1 + scale) + shift
        y = self.attention(v)
        if self.local is not None:
            y = y + _tokens(self.local(_spatial(v)))
        x = x + y
        return x + self.ff(x)


class ObservationEncoder(nn.Module):
    """E. Each sample contains one grayscale image and its geometric mask."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.patch = nn.Conv2d(2, cfg.width, kernel_size=4, stride=4)
        self.position = nn.Parameter(torch.empty(1, SIDE, SIDE, cfg.width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.encoder_layers)))
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1:] != (2, 32, 32):
            raise ValueError("E expects one frame per item [B,2,32,32].")
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        elif not image.is_floating_point():
            raise TypeError(
                "Pass uint8 pixels or floating point channels already scaled to [0,1]."
            )
        tokens = _tokens(self.patch(image))
        return self.norm(self.blocks(tokens + self.position.flatten(1, 2)))


class Predictor(nn.Module):
    """F. One shared one-step transition for filtering and imagination."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.width
        self.action = nn.Embedding(ACTIONS, d)
        nn.init.normal_(self.action.weight, std=0.2)
        self.film = nn.Linear(d, 2 * d * cfg.dynamics_layers)
        self.blocks = nn.ModuleList(Block(cfg, local=True) for _ in range(cfg.dynamics_layers))
        self.delta = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        # Start close to an identity transition, with a nonzero gradient through F.
        nn.init.normal_(self.delta[-1].weight, std=0.1 / math.sqrt(d))
        nn.init.zeros_(self.delta[-1].bias)
        self.norm = nn.LayerNorm(d)

    def forward(self, belief: Tensor, action: Tensor) -> Tensor:
        if action.shape != (belief.shape[0],):
            raise ValueError("One previous or planned command per belief is required.")
        mod = self.film(self.action(action.long())).reshape(
            belief.shape[0], len(self.blocks), 2, 1, belief.shape[-1]
        )
        x = belief
        for block, cond in zip(self.blocks, mod.unbind(1), strict=True):
            x = block(x, cond)
        return self.norm(belief + self.delta(x))


class BeliefUpdater(nn.Module):
    """U. A spatial GRU with a learnable episode prior and output LayerNorm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.width
        self.initial = nn.Parameter(torch.zeros(1, CELLS, d))
        self.gates = nn.Conv2d(2 * d, 2 * d, kernel_size=3, padding=1)
        self.candidate = nn.Conv2d(2 * d, d, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d)
        # Favor the prior mildly at initialization. Visibility never hard-clamps a gate.
        nn.init.constant_(self.gates.bias[d:], -1.0)

    def forward(self, prior: Tensor, features: Tensor) -> Tensor:
        p, e = _spatial(prior), _spatial(features)
        r, g = self.gates(torch.cat((p, e), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((r * p, e), dim=1)).tanh()
        return self.norm(_tokens(p + g * (candidate - p)))


class RecurrentCore(nn.Module):
    """The complete E/F/U filter. The caller owns each episode's state."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.width = cfg.width
        self.encoder = ObservationEncoder(cfg)
        self.predictor = Predictor(cfg)
        self.updater = BeliefUpdater(cfg)

    def _correct(self, features, previous, action, recompute):
        if previous is None:
            if action is not None:
                raise ValueError("There is no preceding command on the first frame.")
            prior = self.updater.initial.expand(features.shape[0], -1, -1)
        else:
            if action is None or previous.shape != features.shape:
                raise ValueError("Provide the matching previous belief and preceding command.")
            prior = _run(self.predictor, recompute, previous, action)
        return _run(self.updater, recompute, prior, features)

    def observe(
        self,
        image: Tensor,
        previous: Tensor | None = None,
        action: Tensor | None = None,
        *,
        recompute: bool = False,
    ) -> Tensor:
        """Consume O_t and, after reset, the actual command a_(t-1)."""
        features = _run(self.encoder, recompute, image)
        return self._correct(features, previous, action, recompute)

    def sequence(
        self,
        images: Tensor,
        actions: Tensor,
        previous: Tensor | None = None,
        *,
        recompute: bool = False,
    ) -> Tensor:
        """Return all corrected states [B,T,64,D].

        A new episode has T-1 commands. A continuation has T commands,
        including the command that crossed the chunk boundary.
        """
        if images.ndim != 5 or images.shape[1] < 1:
            raise ValueError("Expected a nonempty [B,T,2,32,32] sequence.")
        b, t = images.shape[:2]
        offset = int(previous is None)
        if actions.shape != (b, t - offset):
            raise ValueError("Expected T-1 commands on reset or T when continuing a sequence.")
        # Vectorize independent frames along the batch axis. Attention only sees 64 cells.
        frames = _run(self.encoder, recompute, images.flatten(0, 1)).reshape(
            b, t, CELLS, self.width
        )
        states = []
        for j, e in enumerate(frames.unbind(1)):
            a = None if j < offset else actions[:, j - offset]
            previous = self._correct(e, previous, a, recompute)
            states.append(previous)
        return torch.stack(states, dim=1)


class PhysicalDecoder(nn.Module):
    """D. Shared readout at every horizon. No labels are consumed by this module."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.width
        self.fusion = nn.Sequential(Block(cfg, local=True), nn.LayerNorm(d))
        self.robot = nn.Linear(d, 1)
        self.static = nn.Linear(d, 1)
        self.occupancy = nn.Linear(d, 1)
        self.heading = nn.Linear(d, 4)
        self.motion = nn.Linear(d, 5)
        # Keep the original projector RNG stream intact under the same seed.
        # Pool the same 64 fused tokens. No extra context enters the model.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x2B2D)
            self.count = nn.Linear(d, 2)
            self.area = nn.Linear(d, 4)
        # Keep the original bias at initialization. Occupancy mass is unconstrained.
        nn.init.constant_(self.occupancy.bias, -math.log(CELLS - 1))

    def forward(self, states: Tensor) -> dict[str, Tensor]:
        shape = states.shape[:-2]
        x = self.fusion(states.reshape(-1, CELLS, states.shape[-1]))
        pooled = x.mean(dim=1)
        return {
            "count": self.count(pooled).reshape(*shape, 2),
            "area": self.area(pooled).reshape(*shape, 4),
            "robot": self.robot(x).reshape(*shape, CELLS),
            "static": self.static(x).reshape(*shape, SIDE, SIDE),
            "occupancy": self.occupancy(x).reshape(*shape, SIDE, SIDE),
            "heading": self.heading(x).reshape(*shape, SIDE, SIDE, 4),
            "motion": self.motion(x).reshape(*shape, SIDE, SIDE, 5),
        }


class Forecast(NamedTuple):
    states: Tensor
    logits: dict[str, Tensor]

    def probabilities(self) -> dict[str, Tensor]:
        """Heading and motion probabilities are conditional on occupancy at that cell."""
        return {
            key: (
                value.float().sigmoid()
                if key in ("occupancy", "static")
                else value.float().softmax(dim=-1)
            )
            for key, value in self.logits.items()
        }


class RecurrentJEPA(nn.Module):
    """Online filter, action-conditioned rollout, shared decoder and EMA target."""

    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.online = RecurrentCore(cfg)
        self.teacher = copy.deepcopy(self.online).requires_grad_(False).eval()
        self.decoder = PhysicalDecoder(cfg)
        d = cfg.width
        self.projector = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, decay: float):
        """Call once per successful optimizer step, after updating the online weights."""
        if not 0 <= decay <= 1:
            raise ValueError("Expected EMA decay in [0,1].")
        for dest, src in zip(self.teacher.parameters(), self.online.parameters(), strict=True):
            dest.lerp_(src, 1.0 - decay)

    @torch.no_grad()
    def target_sequence(
        self, images: Tensor, actions: Tensor, previous: Tensor | None = None
    ) -> Tensor:
        """Use independent teacher memory, never an online belief or privileged labels."""
        return self.teacher.sequence(images, actions, previous)

    def imagine(self, belief: Tensor, plan: Tensor, *, recompute: bool = False) -> Forecast:
        """Branch at b_t. H0 is b_t itself. No future frame or in-place state update."""
        if belief.ndim != 3 or belief.shape[1:] != (CELLS, self.cfg.width):
            raise ValueError("Expected [B,64,D] belief tokens.")
        if plan.ndim != 2 or plan.shape[0] != belief.shape[0]:
            raise ValueError("Expected a [B,H] command sequence.")
        states = [belief]
        for action in plan.unbind(1):
            states.append(_run(self.online.predictor, recompute, states[-1], action))
        stacked = torch.stack(states, dim=1)
        return Forecast(stacked, _run(self.decoder, recompute, stacked))

    def forward(
        self,
        images: Tensor,
        history_actions: Tensor,
        plan: Tensor,
        previous: Tensor | None = None,
        *,
        recompute: bool = False,
    ) -> Forecast:
        """Predict from an observed prefix alone. For live use, see online.observe()."""
        states = self.online.sequence(images, history_actions, previous, recompute=recompute)
        return self.imagine(states[:, -1], plan, recompute=recompute)
