"""Compact episode storage and the causal input/label boundary for Recurrent JEPA."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import world

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "full"
SCHEMA = "phase2b2d_plus.front15.deterministic.k1.v1"
HORIZON = 10
ANCHORS = 64
FRAMES = ANCHORS + HORIZON
SPLITS = ("train", "val", "test")
CHALLENGE = "body_pairs"
TASKS = ("hidden_count", "partial_body", "one_vs_two", "asymmetric_wall")
MISSING_MOTION = 255
PUBLIC_KEYS = {"wall", "map_id", "robot", "actions", "observed", "facing"}
LABEL_KEYS = {"anchor", "shape", "heading", "motion", "reflected", "conflict", "collision"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def manifest(folder=DATA):
    p = Path(folder) / "manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}. Run python3 generate_data.py first.")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("sensor") != world.SENSOR:
        raise ValueError("Directional sensor data required. Run generate_data.py.")
    if (m.get("schema"), m.get("horizon"), m.get("frames"), m.get("palette")) != (
        SCHEMA,
        HORIZON,
        FRAMES,
        world.PALETTE,
    ):
        raise ValueError("Incompatible dataset")
    if (m["K"], m["anchors"], m["radius"], m["objects"], m["shape_weights"]) != (
        1,
        ANCHORS,
        world.RADIUS,
        [0.5, 0.5],
        list(world.SHAPE_PRIOR),
    ):
        raise ValueError("Incompatible number or size prior")
    return m


def _read(split, part, folder, keys):
    if split not in (*SPLITS, CHALLENGE):
        raise ValueError("Unknown split")
    name = f"{part}.npz"
    path = Path(folder) / split / name
    if digest(path) != manifest(folder)["splits"][split]["sha256"][name]:
        raise ValueError(f"Checksum mismatch for {path}")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != keys:
            raise ValueError(f"Unexpected fields in {name}")
        return {k: z[k] for k in z.files}


def inputs(split, folder=DATA):
    """Load public streams without reading any target archive."""
    return _read(split, "inputs", folder, PUBLIC_KEYS)


def labels(split, folder=DATA):
    """Privileged supervision and evaluation only."""
    return _read(split, "labels", folder, LABEL_KEYS)


def provenance(folder=DATA):
    """Simulation tags are used by the scene browser and data audit only."""
    path = folder / "provenance.npz"
    if digest(path) != manifest(folder).get("augmentation", {}).get("sha256"):
        raise ValueError("Expected the augmented data manifest.")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def memory_index(folder=DATA):
    """Held-out challenge only. Never feed pair IDs, delays or row numbers to the model."""
    return _read(CHALLENGE, "pairs", folder, {"rows", "task", "anchor", "start", "probe"})


def _indices(pub, ids):
    rows = np.atleast_1d(np.asarray(ids))
    if (
        rows.ndim != 1
        or not len(rows)
        or not np.issubdtype(rows.dtype, np.integer)
        or rows.min() < 0
        or rows.max() >= len(pub["robot"])
    ):
        raise ValueError("Pass one or more valid episode indices.")
    return rows.astype(np.intp)


def frames(pub, ids, start=0, stop=FRAMES, *, with_mask=True):
    """Decode [start,stop) in chronological order. No hidden labels are needed."""
    if not 0 <= start < stop <= FRAMES:
        raise ValueError("Invalid frame interval")
    idx = _indices(pub, ids)
    return world.render(
        pub["wall"][pub["map_id"][idx]],
        pub["robot"][idx, start:stop],
        pub["observed"][idx, start:stop],
        pub["facing"][idx, start:stop],
        with_mask=with_mask,
    )


def prefix(pub, ids, t, *, start=0, with_mask=True):
    """Update memory through t, then imagine H10 without new observations.

    If start > 0 pass the state from start-1. Each update after the episode's
    first frame uses the preceding command, including at chunk boundaries.
    """
    if not 0 <= start <= t < ANCHORS:
        raise ValueError("Expected 0 <= start <= t < 64")
    idx = _indices(pub, ids)
    return {
        "images": frames(pub, idx, start, t + 1, with_mask=with_mask),
        "history_actions": pub["actions"][idx, max(start - 1, 0) : t].astype(np.int64),
        "plan": pub["actions"][idx, t : t + HORIZON].astype(np.int64),
        "reset": start == 0,
    }


def targets(pub, truth, ids, t):
    """H0 through H10 labels. Dynamic occupancy is a 64-cell Bernoulli target.

    The model should output probabilities. A single realized future gives
    one binary map at each horizon. No analytic posterior is a training target.
    """
    if not 0 <= t < ANCHORS:
        raise ValueError("Invalid forecast anchor")
    idx = _indices(pub, ids)
    s = slice(t, t + HORIZON + 1)
    shape = truth["shape"][idx]
    loc = world.footprint(truth["anchor"][idx, s], shape[:, None, :])
    order = np.argsort(loc, axis=-1, kind="stable")
    cells = np.take_along_axis(loc, order, axis=-1).astype(np.int64)
    occ = np.zeros((len(idx), HORIZON + 1, 65), np.uint8)
    np.put_along_axis(occ, cells, 1, axis=-1)
    valid = cells < 64

    def field(k):
        values = np.repeat(truth[k][idx, s], 2, axis=-1)
        q = np.take_along_axis(values, order, axis=-1).astype(np.int64)
        q[(~valid) | (q == MISSING_MOTION)] = -100
        return q

    # Zero-based categorical labels. Never passed to either recurrent filter.
    count = np.broadcast_to((shape != 0).sum(-1)[:, None] - 1, cells.shape[:2]).copy()
    return dict(
        occupancy=occ[..., :64].reshape(-1, HORIZON + 1, 8, 8),
        cells=cells,
        robot=pub["robot"][idx, s].astype(np.int64),
        static=pub["wall"][pub["map_id"][idx]],
        heading=field("heading"),
        motion=field("motion"),
        count=count,
        area=valid.sum(-1) - 1,
    )


def empty_streak(observed):
    """Length of the current run of blank dynamic observations, including the initial run."""
    time = np.arange(observed.shape[1], dtype=np.int16)[None, :]
    any_seen = np.any(observed != world.PAD, axis=2)
    last = np.maximum.accumulate(np.where(any_seen, time, -1), axis=1)
    return time - last
