"""Recurrent JEPA K1 training. Each update shares the recurrent prefix across four H10 roots."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import time
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from jepa import data as ds
from jepa.checkpoint import FORMAT
from jepa.fit import Plan, Recipe, Schedule, build_optimizer, probe_cuda, update
from jepa.model import ModelConfig, RecurrentJEPA
from jepa.profiles import PROFILES, add_scale, check_profile
from jepa.training import LossWeights
from jepa.validation import evaluate, show_validation

DEFAULT_MODEL = ModelConfig()


@contextlib.contextmanager
def run_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".trainer.lock").open("a") as lock:
        try:
            import fcntl
        except ImportError:
            pass
        else:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A trainer is already using {folder}.") from exc
        yield


class Stop:
    requested = False

    def __call__(self, signum, frame):
        self.requested = True
        print("\nPausing at the next completed update. Saving last.pt.", flush=True)


@contextlib.contextmanager
def graceful_stop():
    stop = Stop()
    original = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield stop
    finally:
        for sig, old in original.items():
            signal.signal(sig, old)


def atomic_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append(path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def export_metrics(folder, step, best, plan, status):
    """Small self-contained report. Include no data files, weights or optimizer state."""
    tmp = folder / "metrics.zip.tmp"
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=4) as out:
        for name in (
            "run.json",
            "probes.json",
            "updates.jsonl",
            "validation.jsonl",
            "latest_validation.json",
        ):
            path = folder / name
            if path.is_file():
                out.write(path, name)
        out.writestr(
            "progress.json",
            json.dumps(
                {"step": step, "best": best, "plan": asdict(plan), "status": status},
                indent=2,
                allow_nan=False,
            ),
        )
    os.replace(tmp, folder / "metrics.zip")


def recover_logs(folder, step):
    """Keep unrelated or uncommitted tails in a separate file after an abrupt stop."""
    for name in ("updates.jsonl", "validation.jsonl"):
        path = folder / name
        if not path.exists():
            continue
        rows = path.read_bytes().splitlines(keepends=True)
        cut = len(rows)
        for i, line in enumerate(rows):
            try:
                if json.loads(line)["step"] > step:
                    cut = i
                    break
            except (ValueError, KeyError, TypeError):
                cut = i
                break
        if cut < len(rows):
            (folder / f"{name}.{time.time_ns()}.uncommitted").write_bytes(b"".join(rows[cut:]))
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_bytes(b"".join(rows[:cut]))
            os.replace(tmp, path)
            if name == "validation.jsonl":
                if cut:
                    atomic_json(folder / "latest_validation.json", json.loads(rows[cut - 1]))
                else:
                    (folder / "latest_validation.json").unlink(missing_ok=True)


def save_checkpoint(
    folder, model, optimizer, contract, step, best, plan, device, hardware, is_best
):
    """The last checkpoint owns recovery. Hard links keep best immutable on later replaces."""
    last = folder / "last.pt"
    tmp = folder / "last.pt.tmp"
    state = {
        "format": FORMAT,
        "contract": contract,
        "step": step,
        "best": best,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "plan": asdict(plan),
        "hardware": hardware,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, last)
    if is_best:
        link_best(folder)


def link_best(folder):
    tmp = folder / "best.pt.tmp"
    tmp.unlink(missing_ok=True)
    try:
        os.link(folder / "last.pt", tmp)
    except OSError:
        shutil.copyfile(folder / "last.pt", tmp)
    os.replace(tmp, folder / "best.pt")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    add_scale(p)
    p.add_argument("--data", type=Path, help="Override data/<scale>.")
    p.add_argument("--run-dir", type=Path, help="Override runs/<scale>.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue from last.pt in the run directory.",
    )
    p.add_argument(
        "--stop-after",
        type=int,
        help="Absolute update number. Leaves the schedule unchanged.",
    )
    p.add_argument(
        "--micro",
        type=int,
        help="Explicit even microbatch size. Bypasses CUDA probing.",
    )
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Force checkpointing with a manual microbatch.",
    )
    p.add_argument("--retune", action="store_true", help="Repeat CUDA probes on resume.")
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    # None means inherit the checkpoint on resume.
    p.add_argument(
        "--epochs", type=int, help="Total epochs on a fresh run (full 6, current 3)."
    )
    p.add_argument(
        "--episodes-per-update",
        dest="episodes",
        type=int,
        help="Effective episodes per step (32).",
    )
    p.add_argument("--peak-lr", type=float, help="Peak learning rate (1e-4).")
    p.add_argument(
        "--warmup",
        type=int,
        help="Warmup updates (512, capped at 20 percent of the run).",
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--val-episodes", type=int, help="Fixed validation episodes (256).")
    p.add_argument("--val-every", type=int, help="Validation interval in updates (512).")
    args = p.parse_args(argv)
    profile = PROFILES[args.scale]
    args.data = args.data or profile.data
    args.run_dir = args.run_dir or profile.run
    if min(args.save_every, args.log_every, args.threads) <= 0 or (
        args.stop_after is not None and args.stop_after < 1
    ):
        p.error("Intervals, thread count and stop time must be positive.")
    if args.recompute and args.micro is None:
        p.error("Use --micro N with --recompute or omit both for automatic selection.")
    if args.retune and args.micro is not None:
        p.error("Choose automatic retuning or an explicit microbatch.")
    return args


def execution(args):
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but this PyTorch environment cannot use CUDA.")
    device = torch.device(name)
    available = name == "cuda" and torch.cuda.is_bf16_supported()
    bf16 = available if args.precision == "auto" else args.precision == "bf16"
    if name == "cuda" and bf16 and not available:
        raise ValueError("Use --precision fp32 on this GPU.")
    hardware = {
        "name": torch.cuda.get_device_name(device) if name == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "bf16": bf16,
    }
    return device, bf16, hardware


def training_contract(folder, args, saved, cfg):
    m = check_profile(folder, PROFILES[args.scale])
    if (m["K"], m["anchors"], m["horizon"], m["frames"]) != (1, 64, 10, 74):
        raise ValueError("Expected Recurrent JEPA K1 with 64 anchors, 74 frames and H10.")
    values = (
        dict(saved["contract"]["recipe"])
        if saved
        else asdict(Recipe(epochs=PROFILES[args.scale].epochs))
    )
    for key in values:
        val = getattr(args, key)
        if val is not None:
            values[key] = val
    recipe = Recipe(**values)
    contract = {
        "schema": m["schema"],
        "data": {k: m["splits"][k] for k in ("train", "val")},
        "model": asdict(cfg),
        "recipe": asdict(recipe),
        "weights": asdict(LossWeights()),
        "sampler": "epoch-permutation-four-strata-v1",
    }
    if saved and saved["contract"] != contract:
        bad = [k for k in contract if saved["contract"].get(k) != contract[k]]
        raise ValueError(
            f"Resume mismatch in {bad}. Keep the original schedule and dataset or start a new --run-dir."
        )
    return recipe, contract


def select_plan(args, recipe, model, optimizer, train_data, device, bf16, previous):
    if args.micro is not None:
        return Plan(args.micro, args.recompute).check(recipe.episodes), []
    if previous and not args.retune:
        return Plan(**previous).check(recipe.episodes), []
    if device.type == "cpu":
        return Plan(2, True), []
    return probe_cuda(model, optimizer, *train_data, device, bf16, recipe.episodes)


def run(args, cfg=DEFAULT_MODEL):
    torch.set_num_threads(args.threads)
    device, bf16, hardware = execution(args)
    folder = args.run_dir.resolve()
    with run_lock(folder):
        return _run_locked(args, cfg, folder, device, bf16, hardware)


def _run_locked(args, cfg, folder, device, bf16, hardware):
    last = folder / "last.pt"
    saved = None
    if args.resume:
        if not last.is_file():
            raise ValueError(f"No checkpoint at {last}. Omit --resume for a fresh run.")
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved.get("format") != FORMAT:
            raise ValueError("Incompatible checkpoint format.")
    elif any(
        (folder / name).exists()
        for name in ("last.pt", "best.pt", "updates.jsonl", "validation.jsonl")
    ):
        raise ValueError(
            f"Existing results in {folder}. Use --resume or a different --run-dir."
        )
    recipe, contract = training_contract(args.data, args, saved, cfg)
    schedule = Schedule(recipe, contract["data"]["train"]["episodes"])
    step = saved["step"] if saved else 0
    finish = min(args.stop_after or schedule.total, schedule.total)
    if step >= finish:
        if step and saved["best"]["step"] == step and not (folder / "best.pt").exists():
            link_best(folder)
        print(
            f"Already at update {step}/{schedule.total}. No updates requested.",
            flush=True,
        )
        return step
    if args.micro is not None:
        Plan(args.micro, args.recompute).check(recipe.episodes)

    train_data = (ds.inputs("train", args.data), ds.labels("train", args.data))
    val_cache = {}
    val_data = (ds.inputs("val", args.data), ds.labels("val", args.data))
    torch.manual_seed(recipe.seed)
    model = RecurrentJEPA(cfg).to(device)
    optimizer = build_optimizer(model, device, recipe.peak_lr)
    best = {"step": 0, "score": None}
    previous = None
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        for group in saved["optimizer"]["param_groups"]:
            group["fused"] = device.type == "cuda"
        optimizer.load_state_dict(saved["optimizer"])
        best = saved["best"]
        if saved["hardware"] == hardware:
            previous = saved["plan"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        recover_logs(folder, step)
        if best["step"] == step and (
            not (folder / "best.pt").exists() or not (folder / "best.pt").samefile(last)
        ):
            link_best(folder)
        del saved
    print(
        f"Recurrent JEPA | {args.scale} | {schedule.count:,} episodes | {hardware['name']} | torch {hardware['torch']} | BF16={bf16} | K1 H10 | "
        f"{recipe.epochs} epochs x {schedule.per_epoch} updates | {step} -> {finish}/{schedule.total}",
        flush=True,
    )
    print(
        f"{recipe.episodes} episodes/update x 4 roots | BPTT from frame 0 | {folder}",
        flush=True,
    )
    plan, probes = select_plan(
        args, recipe, model, optimizer, train_data, device, bf16, previous
    )
    print(
        f"SELECTED {plan.micro} x {recipe.episodes // plan.micro} accumulation | "
        f"recompute={plan.recompute} | first validation by update {min(128, recipe.val_every, finish)}"
        if step == 0
        else f"RESUMED | micro={plan.micro} | recompute={plan.recompute} | best {best['step']}",
        flush=True,
    )
    if probes:
        atomic_json(folder / "probes.json", probes)
    atomic_json(
        folder / "run.json",
        {
            "format": FORMAT,
            "contract": contract,
            "scale": args.scale,
            "hardware": hardware,
            "per_epoch": schedule.per_epoch,
            "total": schedule.total,
            "plan": asdict(plan),
            "start": step,
        },
    )
    start_time = time.perf_counter()
    initial = step
    average = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with graceful_stop() as stop:
        while step < finish:
            rows, times = schedule.batch(step)
            lr, ema = schedule.coefficients(step + 1)
            begin = time.perf_counter()
            plan, train = update(
                model, optimizer, *train_data, rows, times, device, bf16, plan, lr, ema
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - begin
            step += 1
            average = dt if average is None else 0.9 * average + 0.1 * dt
            epoch = 1 + (step - 1) // schedule.per_epoch
            peak = (
                torch.cuda.max_memory_allocated(device) / 2**30
                if device.type == "cuda"
                else None
            )
            rec = {
                "step": step,
                "epoch": epoch,
                "times": times,
                "losses": train,
                "lr": lr,
                "ema": ema,
                "step_seconds": dt,
                "peak_gib": peak,
                "plan": asdict(plan),
            }
            append(folder / "updates.jsonl", rec)
            validate = (
                step == 128
                or step % recipe.val_every == 0
                or step % schedule.per_epoch == 0
                or step == finish
            )
            if step == initial + 1 or step % args.log_every == 0 or validate or stop.requested:
                mem = f" | peak {peak:.2f} GiB" if peak is not None else ""
                print(
                    f"E{epoch:02d} {step:6d}/{schedule.total} | loss {train['total']:.4f} | "
                    f"occ H0/future {train['now']:.3f}/{train['future']:.3f} | align {train['alignment']:.3f} | "
                    f"count/area CE {train['count']:.3f}/{train['area']:.3f} | "
                    f"grad {train['grad']:.2f} | lr {lr:.2e} | {average:.2f} s/update{mem} | "
                    f"train ETA {(finish - step) * average / 3600:.2f} h",
                    flush=True,
                )
            better = False
            if validate and (not stop.requested or step == schedule.total):
                try:
                    results = evaluate(
                        model,
                        *val_data,
                        recipe.val_episodes,
                        device,
                        bf16,
                        min(16, max(4, plan.micro)),
                        cache=val_cache,
                    )
                except Exception:
                    save_checkpoint(
                        folder,
                        model,
                        optimizer,
                        contract,
                        step,
                        best,
                        plan,
                        device,
                        hardware,
                        False,
                    )
                    raise
                better = best["score"] is None or results["score"] < best["score"]
                if better:
                    best = {"score": results["score"], "step": step}
                show_validation(step, results, best["step"])
                append(
                    folder / "validation.jsonl",
                    {"step": step, "epoch": epoch, "best": best, **results},
                )
                atomic_json(
                    folder / "latest_validation.json",
                    {"step": step, "best": best, **results},
                )
            if step == 1 or step % args.save_every == 0 or validate or stop.requested:
                save_checkpoint(
                    folder,
                    model,
                    optimizer,
                    contract,
                    step,
                    best,
                    plan,
                    device,
                    hardware,
                    better,
                )
            if stop.requested:
                break
            if validate and step < finish:
                export_metrics(folder, step, best, plan, "RUNNING")
    status = "DONE" if step == schedule.total else "PAUSED"
    summary = {
        "status": status,
        "step": step,
        "total": schedule.total,
        "per_epoch": schedule.per_epoch,
        "best": best,
        "plan": asdict(plan),
        "elapsed_s_this_session": time.perf_counter() - start_time,
    }
    atomic_json(folder / "summary.json", summary)
    export_metrics(folder, step, best, plan, status)
    print(
        f"JEPA TRAIN {status} | {step}/{schedule.total} | best {best['step']} | {folder}",
        flush=True,
    )
    return step


if __name__ == "__main__":
    try:
        run(parse_args())
    except (FileNotFoundError, ValueError, FloatingPointError) as exc:
        raise SystemExit(str(exc)) from exc
