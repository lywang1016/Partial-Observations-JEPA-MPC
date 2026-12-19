"""Build the two reproducible K1 profiles locally. Full also prepares current."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from jepa import augment, checks
from jepa import data as ds
from jepa import sampling as sim
from jepa import world as w
from jepa.profiles import BLOCK_MAPS, CURRENT, FULL, PROFILES, add_scale, check_profile
from lookout.catalog import empty_views, memory_pairs

SEED = sim.DEFAULT_SEED


def verify(folder, profile):
    """Re-running the command must never replace an existing collection."""
    meta = check_profile(folder, profile)
    aug = meta["augmentation"]
    if (meta["seed"], aug["seed"]) != (SEED, augment.SEED):
        raise ValueError(f"Different generation recipe at {folder}. Use another --data-root.")
    for split in (*ds.SPLITS, ds.CHALLENGE):
        for name, expected in meta["splits"][split]["sha256"].items():
            if ds.digest(folder / split / name) != expected:
                raise ValueError(f"Checksum failed for {folder / split / name}")
    for name, signature in [
        ("provenance.npz", aug["sha256"]),
        ("demos.json", meta["demos_sha256"]),
    ]:
        if ds.digest(folder / name) != signature:
            raise ValueError(f"Checksum failed for {folder / name}")
    print(f"{profile.name} | verified all checksums in {folder}", flush=True)
    return meta


def layouts():
    # Preserve the original rejection order. Reserve all held-out maps BEFORE
    # extending the train set, including their rotations and reflections.
    seen = set()
    train_rng = sim.stream(SEED, 0, 0)
    initial = sim.maps(BLOCK_MAPS, train_rng, seen)
    heldout = {}
    for i, (name, n) in enumerate((("val", 256), ("test", 512)), start=1):
        walls = sim.maps(n, sim.stream(SEED, i, 0), seen)
        heldout[name] = sim.episodes(walls, SEED, i)
    demos = {"memory": memory_pairs(seen.copy()), "empty": empty_views(heldout["test"][0])}
    pairs = sim.challenge(128, SEED, seen)
    checks.check_pairs(*pairs)
    heldout[ds.CHALLENGE] = pairs
    # Keep the auxiliary GUI memory layouts out of the expanded set as well.
    for _, branch, _ in demos["memory"]:
        wall = np.zeros((8, 8), dtype=np.uint8)
        wall.flat[branch[0]] = 1
        seen.add(w.canonical(wall))
    return initial, train_rng, seen, heldout, demos


def train_arrays(profile, initial, rng, seen):
    # The 4 blocks use independent episode and intervention RNGs. One shared
    # canonical map set excludes duplicates. Never tile an episode or a map.
    blocks = profile.maps // BLOCK_MAPS
    combined = [{}, {}, {}]
    for i in range(blocks):
        walls = initial if i == 0 else sim.maps(BLOCK_MAPS, rng, seen)
        print(
            f"{profile.name} | block {i + 1}/{blocks} | simulating {len(walls):,} maps",
            flush=True,
        )
        pub, gt = sim.episodes(walls, SEED + i, 0)
        shapes = gt["shape"].copy()
        quota = profile.block_counts(i)
        tags = augment.augment(pub, gt, quota, augment.SEED + i)
        if not np.array_equal(gt["shape"], shapes):
            raise AssertionError("Augmentation changed physical configuration")
        checks.check_interactions(pub, gt, tags, quota)
        pub["map_id"] += i * BLOCK_MAPS
        tags["mate"][tags["mate"] >= 0] += i * BLOCK_MAPS * sim.ROOTS
        for dest, source in zip(combined, (pub, gt, tags)):
            for field, values in source.items():
                n = len(values)
                if i == 0:
                    dest[field] = np.empty((blocks * n, *values.shape[1:]), values.dtype)
                dest[field][i * n : (i + 1) * n] = values
        print(f"  verified {quota[2]:,} pairs and {quota[3]:,} conflicts", flush=True)
        del pub, gt, tags
    if tuple(np.bincount(combined[2]["kind"])) != profile.counts:
        raise AssertionError("Training mix mismatch")
    return combined


def build(folder, profile, base, rng, seen, heldout, demos):
    pub, gt, tags = train_arrays(profile, base, rng, seen)
    print(f"{profile.name} | compressing {len(gt['shape']):,} training episodes", flush=True)
    splits = {"train": sim.save(folder, "train", pub, gt)}
    for name, fields in heldout.items():
        splits[name] = sim.save(folder, name, *fields)
    np.savez_compressed(folder / "provenance.npz", **tags)
    (folder / "demos.json").write_text(
        json.dumps(demos, separators=(",", ":")), encoding="utf-8"
    )
    meta = {
        "schema": ds.SCHEMA,
        "sensor": w.SENSOR,
        "seed": SEED,
        "camera_seeds": {k: sim.camera_seed(SEED, i) for i, k in enumerate(ds.SPLITS)},
        "profile": profile.name,
        "numpy": np.__version__,
        "K": 1,
        "anchors": ds.ANCHORS,
        "horizon": ds.HORIZON,
        "frames": ds.FRAMES,
        "radius": w.RADIUS,
        "objects": [0.5, 0.5],
        "shape_weights": list(w.SHAPE_PRIOR),
        "actions": list(w.ACTIONS),
        "palette": w.PALETTE,
        "splits": splits,
        "demos_sha256": ds.digest(folder / "demos.json"),
        "augmentation": {
            "seed": augment.SEED,
            "episodes": dict(zip(augment.LABELS, profile.counts)),
            "sha256": ds.digest(folder / "provenance.npz"),
            "block_maps": BLOCK_MAPS,
            "episode_seeds": [SEED + i for i in range(profile.maps // BLOCK_MAPS)],
            "augmentation_seeds": [augment.SEED + i for i in range(profile.maps // BLOCK_MAPS)],
        },
    }
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return verify(folder, profile)


def generate(root, selected, audit=False):
    start = perf_counter()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    shared = None
    reference = None
    for profile in (CURRENT, FULL) if selected == FULL else (CURRENT,):
        dest = root / profile.name
        if dest.exists() and any(dest.iterdir()):
            meta = verify(dest, profile)
        else:
            if shared is None:
                print(
                    "Building original maps, held-out pairs and GUI scenarios ...", flush=True
                )
                shared = layouts()
            with tempfile.TemporaryDirectory(dir=root, prefix=".generating-") as tmp:
                stage = Path(tmp) / profile.name
                stage.mkdir()
                meta = build(stage, profile, *shared)
                if reference is not None and heldout_ids(meta) != reference:
                    raise ValueError(
                        "Held-out splits differ across profiles. Check NumPy versions."
                    )
                stage.replace(dest)
        if reference is not None and heldout_ids(meta) != reference:
            raise ValueError("Held-out splits differ across profiles.")
        reference = heldout_ids(meta)
        if audit:
            checks.audit(dest)
            tags = ds.provenance(dest)
            checks.check_interactions(
                ds.inputs("train", dest), ds.labels("train", dest), tags, profile.counts
            )
            print(
                f"{profile.name} | all transitions, observations and matched events verified",
                flush=True,
            )
        print(
            f"{profile.name} | {profile.maps:,} maps | {profile.episodes:,} episodes | {dest}",
            flush=True,
        )
        print(
            "  "
            + " | ".join(f"{k} {n:,}" for k, n in meta["augmentation"]["episodes"].items()),
            flush=True,
        )
    print(
        f"Ready in {perf_counter() - start:.1f}s | 2,048 validation and 4,096 test episodes | 512 pairs"
    )


def heldout_ids(meta):
    return [meta["splits"][k] for k in ("val", "test", ds.CHALLENGE)] + [meta["demos_sha256"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_scale(parser)
    parser.add_argument("--data-root", type=Path, default=ds.ROOT / "data")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Also replay every recorded transition and validate the splits.",
    )
    args = parser.parse_args()
    try:
        generate(args.data_root, PROFILES[args.scale], args.audit)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
