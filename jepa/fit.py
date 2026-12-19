"""Schedule, deterministic K1 sampling and the single-update primitive for Recurrent JEPA."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .training import LossWeights, make_batch, training_pass

DEFAULT_WEIGHTS = LossWeights()


@dataclass(frozen=True)
class Recipe:
    epochs: int = 3
    episodes: int = 32
    peak_lr: float = 1e-4
    warmup: int = 512
    seed: int = 42
    val_episodes: int = 256
    val_every: int = 512

    def __post_init__(self):
        if self.episodes < 2 or self.episodes % 2 or self.episodes > 128:
            raise ValueError("Use an even number of episodes per update between 2 and 128.")
        if (
            min(self.epochs, self.val_episodes, self.val_every) < 1
            or self.seed < 0
            or self.warmup < 0
        ):
            raise ValueError("Invalid duration, validation size, seed or warmup.")
        if not math.isfinite(self.peak_lr) or self.peak_lr <= 0:
            raise ValueError("Expected a positive, finite learning rate.")


@dataclass(frozen=True)
class Plan:
    micro: int
    recompute: bool

    def check(self, episodes):
        if self.micro < 2 or self.micro % 2 or episodes % self.micro:
            raise ValueError("Microbatch must be an even divisor of episodes per update.")
        return self


class Schedule:
    """Each epoch visits every episode once. No dependence on microbatch partition."""

    def __init__(self, recipe: Recipe, count: int):
        if count % recipe.episodes or count < recipe.episodes:
            raise ValueError(
                "The number of training episodes must be divisible by episodes per update."
            )
        self.recipe = recipe
        self.count = count
        self.per_epoch = count // recipe.episodes
        self.total = self.per_epoch * recipe.epochs
        self._epoch = -1

    def batch(self, completed: int):
        if not 0 <= completed < self.total:
            raise ValueError("Update outside the schedule")
        epoch, within = divmod(completed, self.per_epoch)
        if epoch != self._epoch:
            self._order = np.random.default_rng([self.recipe.seed, epoch, 1]).permutation(
                self.count
            )
            self._epoch = epoch
        n = self.recipe.episodes
        rows = self._order[within * n : (within + 1) * n]
        rng = np.random.default_rng([self.recipe.seed, completed, 2])
        times = tuple(int(x) for x in np.arange(0, 64, 16) + rng.integers(0, 16, size=4))
        return rows, times

    def coefficients(self, step: int):
        """One-based step. Pausing never changes either curve."""
        warm = min(self.recipe.warmup, self.total // 5)
        if step <= warm:
            scale = 0.02 + 0.98 * step / warm
        else:
            progress = (step - warm - 1) / max(1, self.total - warm - 1)
            scale = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        ratio = (step - 1) / max(1, self.total - 1)
        decay = 0.99 + 0.0095 * (1 - math.cos(math.pi * ratio)) / 2
        return self.recipe.peak_lr * scale, decay


def build_optimizer(model, device, lr):
    groups = [[], []]
    for name, p in model.named_parameters():
        if p.requires_grad:
            no_decay = p.ndim < 2 or name.endswith((".position", ".initial", "action.weight"))
            groups[int(no_decay)].append(p)
    return torch.optim.AdamW(
        [
            {"params": groups[0], "weight_decay": 0.04},
            {"params": groups[1], "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )


def backward_micro(model, public, truth, ids, times, device, bf16, recompute, divisor, weights):
    batch = make_batch(public, truth, ids, times, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        result = training_pass(model, batch, weights=weights, recompute=recompute)
    losses = result.losses
    if len(ids) > 2 and weights.variance:
        # Match the original variance floor over consecutive pairs of episodes.
        # The other terms reduce independently. t=0 padding is identical across rows.
        roots = (
            result.forecast.states[:, 0].float().reshape(len(ids) // 2, 2, len(times), 64, -1)
        )
        std = (roots.var(dim=1, unbiased=False) + 1e-4).sqrt()
        variance = (0.5 - std).relu().mean()
        losses["total"] = losses["total"] + weights.variance * (variance - losses["variance"])
        losses["variance"] = variance
    (losses["total"] / divisor).backward()
    return {k: v.detach() / divisor for k, v in losses.items()}


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def smaller(plan: Plan) -> Plan | None:
    if not plan.recompute:
        return Plan(plan.micro, True)
    for n in range(plan.micro - 2, 1, -2):
        if plan.micro % n == 0:
            return Plan(n, True)
    return None


def update(
    model,
    optimizer,
    public,
    truth,
    ids,
    times,
    device,
    bf16,
    plan,
    lr,
    decay,
    weights=DEFAULT_WEIGHTS,
):
    """Retry only a failed forward/backward. Never replay a committed optimizer or EMA step."""
    model.train()
    plan.check(len(ids))
    for group in optimizer.param_groups:
        group["lr"] = lr
    while True:
        optimizer.zero_grad(set_to_none=True)
        reduced = {}
        try:
            for start in range(0, len(ids), plan.micro):
                terms = backward_micro(
                    model,
                    public,
                    truth,
                    ids[start : start + plan.micro],
                    times,
                    device,
                    bf16,
                    plan.recompute,
                    len(ids) // plan.micro,
                    weights,
                )
                for k, v in terms.items():
                    reduced[k] = reduced.get(k, 0) + v
            break
        except torch.cuda.OutOfMemoryError:
            nxt = smaller(plan)
            if device.type != "cuda" or nxt is None:
                raise
        optimizer.zero_grad(set_to_none=True)
        clear_cuda()
        plan = nxt
        print(
            f"CUDA OOM before step. Replaying the same episodes with {plan}.",
            flush=True,
        )
    parameters = [p for p in model.parameters() if p.requires_grad]
    reduced["grad"] = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    numbers = torch.stack(tuple(reduced.values())).float().cpu().tolist()
    if not all(map(math.isfinite, numbers)):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Invalid loss. Optimizer and teacher were left unchanged.")
    optimizer.step()
    model.update_teacher(decay)
    optimizer.zero_grad(set_to_none=True)
    return plan, dict(zip(reduced, numbers, strict=True))


def probe_cuda(
    model, optimizer, public, truth, device, bf16, episodes, weights=DEFAULT_WEIGHTS
):
    """Benchmark worst-prefix microbatches without changing any weights or RNG streams."""
    model.train()
    clear_cuda()
    # AdamW needs two FP32 moments once. Restored optimizers already own these tensors.
    reserve = None
    if not optimizer.state:
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        reserve = torch.empty(2 * count, device=device, dtype=torch.float32)
    ids = np.arange(episodes)
    times = (15, 31, 47, 63)
    results = []
    choices = [n for n in range(2, episodes + 1, 2) if episodes % n == 0]
    print(
        "CUDA probes | 64 real frames + H10 | AdamW moments budgeted | no weight updates",
        flush=True,
    )
    for recompute in (False, True):
        for n in choices:
            clear_cuda()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            free, total = torch.cuda.mem_get_info()
            max_reserved = free + torch.cuda.memory_reserved() - max(0.08 * total, 512 * 2**20)
            plan = Plan(n, recompute)
            oom = False
            try:

                def trial(n=n, recompute=recompute):
                    return backward_micro(
                        model,
                        public,
                        truth,
                        ids[:n],
                        times,
                        device,
                        bf16,
                        recompute,
                        1,
                        weights,
                    )

                warm = trial()
                if not torch.isfinite(warm["total"]).item():
                    raise FloatingPointError("Non-finite probe loss")
                # For accumulation, time with gradient buffers already resident.
                if n == episodes:
                    model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(2):
                    trial()
                    if n == episodes:
                        model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) / 2
                peak = torch.cuda.max_memory_reserved()
                item = {
                    "micro": n,
                    "recompute": recompute,
                    "seconds_per_micro": elapsed,
                    "reserved_gib": peak / 2**30,
                    "episodes_s": n / elapsed,
                    "fits": peak <= max_reserved,
                }
            except torch.cuda.OutOfMemoryError:
                oom = True
                item = {"micro": n, "recompute": recompute, "fits": False, "oom": True}
            finally:
                model.zero_grad(set_to_none=True)
            results.append(item)
            if oom:
                print(f"  {plan} | OOM", flush=True)
                break
            print(
                f"  {plan} | {n / elapsed:.2f} ep/s | peak reserved {peak / 2**30:.2f} GiB | "
                f"{'ok' if item['fits'] else 'low headroom'}",
                flush=True,
            )
            if not item["fits"]:
                break
    del reserve
    clear_cuda()
    viable = [r for r in results if r["fits"]]
    if not viable:
        raise RuntimeError(
            "No two-episode CUDA plan with sufficient memory. Free GPU memory or use CPU."
        )
    best = max(viable, key=lambda item: item["episodes_s"])
    return Plan(best["micro"], best["recompute"]), results
