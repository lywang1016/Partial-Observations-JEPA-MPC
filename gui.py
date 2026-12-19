"""Native Recurrent JEPA, paired replay and active sensing MPC."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from jepa.profiles import PROFILES, add_scale


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_scale(p)
    p.add_argument("--data", type=Path, help="Override data/<scale>.")
    p.add_argument("--engine", choices=["jepa", "bayes"], default="jepa")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--risk", type=int, default=20)
    p.add_argument("--explore", type=int, default=30)
    p.add_argument("--horizon", type=int, default=10)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int)
    g.add_argument("--scene", type=Path)
    g.add_argument("--showcase", type=int, choices=range(1, 8))
    g.add_argument("--memory", type=int, metavar="PAIR_1_TO_512")
    g.add_argument("--empty", type=int, metavar="ENTRY_1_TO_78")
    g.add_argument(
        "--pair",
        type=int,
        metavar="ID_0_TO_511",
        help="Zero-based eval pair from pairs.csv. Default 421.",
    )
    g.add_argument("--train-row", type=int, metavar="ROW")
    p.add_argument("--alternate", action="store_true", help="Open B or Turn.")
    p.add_argument(
        "--suffix", action="store_true", help="Only the common suffix at the initial anchor."
    )
    p.add_argument(
        "--compare", action="store_true", help="Show both sides with the recorded plan."
    )
    p.add_argument("--snapshot", type=Path, help="Save the opening screen to a PNG and exit.")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Headless check of the selected model and all seven readouts.",
    )
    return p


def main():
    cli = parser()
    args = cli.parse_args()
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if args.snapshot or args.smoke:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        import pygame as pg
    except ImportError:
        cli.error("Install pygame with python3 -m pip install pygame==2.6.1")
    from dataclasses import replace

    import numpy as np

    from lookout.app import App
    from lookout.engines import Bayes, Jepa
    from lookout.mpc import Controls
    from lookout.scenes import (
        FEATURES,
        challenge,
        configure,
        empty,
        load,
        memory,
        open_scene,
        training,
    )
    from lookout.world import random_scene

    try:
        profile = PROFILES[args.scale]
        configure(profile, args.data)
        cfg = Controls(args.horizon, args.risk, args.explore).validate()
        if args.size and min(args.size) < 320:
            cli.error("Window dimensions must be at least 320.")
        if args.engine == "bayes" and args.checkpoint:
            cli.error("--checkpoint requires --engine jepa")
        side = int(args.alternate)
        if args.scene:
            q = load(args.scene)
        else:
            if args.seed is not None:
                s = random_scene(args.seed)
            elif args.memory is not None:
                if not 1 <= args.memory <= 512:
                    cli.error("Choose a memory pair from 1 to 512.")
                s = memory(args.memory - 1, side)
            elif args.empty is not None:
                if not 1 <= args.empty <= 78:
                    cli.error("Choose an empty-view entry from 1 to 78.")
                s = empty(args.empty - 1, side)
            elif args.showcase is not None:
                s = FEATURES[args.showcase - 1][1]
            elif args.train_row is not None:
                if not 0 <= args.train_row < profile.episodes:
                    cli.error("Invalid train row.")
                s = training(args.train_row)
            else:
                i = 421 if args.pair is None else args.pair
                if not 0 <= i < 512:
                    cli.error("Pair IDs run from 0 to 511.")
                s = challenge(i, side)
            q = open_scene(s, cfg)
        if args.suffix:
            q = replace(q, forget=True, since=0).validate()
        if args.compare and not q.scene.pair.startswith("pair/"):
            cli.error("--compare requires a held-out --pair.")
        engine = (
            Bayes() if args.engine == "bayes" else Jepa(args.device, args.checkpoint, args.fp32)
        )
        print(f"{engine.title} | {engine.label} | {q.scene.name}", flush=True)
        app = App(engine, q, tuple(args.size) if args.size else None)
        try:
            if args.compare or (args.smoke and q.scene.pair.startswith("pair/")):
                app.action("compare")
                app.collect(block=True)
                z = app.report
                if (
                    z is None
                    or not np.isfinite(z.errors).all()
                    or z.scores[0, 1] != z.scores[1, 1]
                ):
                    raise RuntimeError("Failed paired replay")
                print(
                    f"Recorded plan | pair {z.index} | event A {z.scores[0, 0]:.5f} B {z.scores[1, 0]:.5f} | common suffix {z.scores[0, 1]:.5f}"
                )
                if not args.compare:
                    app.hide()
            app.draw((-1, -1))
            if args.snapshot:
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                pg.image.save(app.c.s, str(args.snapshot))
                print("Saved", args.snapshot)
            if args.smoke:
                v = app.view
                sizes = dict(
                    count=2, area=4, robot=64, static=64, occupancy=64, heading=256, motion=320
                )
                for key, n in sizes.items():
                    val = v.forecast[key]
                    if val.shape[0] != 11 or val[0].size != n or not np.isfinite(val).all():
                        raise RuntimeError(f"Invalid {key} head")
                    if key not in ("static", "occupancy"):
                        mass = val.sum(-1)
                        if key in ("heading", "motion"):
                            mass = mass[v.forecast["occupancy"] > 0]
                        if not np.allclose(mass, 1, atol=1e-5):
                            raise RuntimeError(f"Invalid {key} normalization")
                print(f"GUI PASS | {engine.title} | 7 heads | H0–H10 | {q.frames} input frames")
            elif not args.snapshot:
                app.loop()
        finally:
            app.shutdown()
    except (FileNotFoundError, ValueError, KeyError, OSError, RuntimeError, pg.error) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
