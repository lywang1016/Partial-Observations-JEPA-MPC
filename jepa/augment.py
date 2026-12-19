"""Train-only augmentation on the ordinary 8x8 maps. No evaluation data or torch imports."""

from __future__ import annotations

import numpy as np

from jepa import data as ds
from jepa import world as w

from . import sampling as regular

SEED = 20261219
LABELS = ("natural", "two_singles", "rigid_bar", "body_conflict")


def lanes(walls):
    """Find two parallel strips with exactly one blocked exit. No fixed scene templates."""
    lanes = np.array(
        [
            (p, w.NEXT[p, w.RIGHT if d < 2 else w.DOWN], d)
            for d in range(4)
            for p in range(64)
            if w.NEXT[p, w.RIGHT if d < 2 else w.DOWN] < 64
        ]
    )
    a, b, d = lanes.T
    blocked = w.wall_table(walls)

    def run(p, delta):
        lengths = np.zeros((len(walls), len(p)), dtype=np.int8)
        for i in range(7):
            p = w.NEXT[p, delta]
            lengths += (lengths == i) & ~blocked[:, p]
        return lengths

    front = np.stack([run(p, d) for p in (a, b)], axis=-1)
    back = np.stack([run(p, d ^ 1) for p in (a, b)], axis=-1)
    valid = ~blocked[:, a] & ~blocked[:, b] & (back.min(-1) >= 2) & ((front == 0).sum(-1) == 1)
    mid, feature = np.nonzero(valid)
    return mid, lanes[feature], front[mid, feature], back[mid, feature]


def select_tracks(pub, gt, rng, quota):
    """Match existing rows on the same map. Preserve every row's number, size and orientation."""
    mids, laneset, front, back = lanes(pub["wall"])
    bounds = np.searchsorted(mids, np.arange(len(pub["wall"]) + 1))
    shape = gt["shape"].reshape(-1, 8, 2)
    candidates, others = [], []
    for m, typ in enumerate(shape):
        two = np.flatnonzero((typ == [1, 1]).all(1))
        if not len(two):
            continue
        choices = np.arange(bounds[m], bounds[m + 1])
        if not len(choices):
            continue
        orientations = np.where(laneset[choices, 2] < 2, w.HORIZONTAL, w.VERTICAL)
        bar = np.flatnonzero((typ[:, 1] == 0) & np.isin(typ[:, 0], orientations))
        rng.shuffle(bar)
        rng.shuffle(two)
        for j, row in enumerate(two):
            if j < len(bar):
                use = choices[orientations == typ[bar[j], 0]]
                # Randomize ties, cover more maps before assigning a second pair.
                candidates.append((j + rng.random(), m * 8 + row, m * 8 + bar[j], use))
            else:
                others.append((m * 8 + row, choices))

    candidates.sort(key=lambda item: item[0])
    pairs = quota[2]
    if len(candidates) < pairs:
        raise ValueError("Insufficient paired training slots")
    chosen = [(a, b, choices) for _, a, b, choices in candidates[:pairs]]
    others += [(a, choices) for _, a, _, choices in candidates[pairs:]]
    rng.shuffle(others)
    chosen += [(a, -1, choices) for a, choices in others[: quota[1] - pairs]]
    single, bar, tracks = [], [], []
    for a, b, choices in chosen:
        # Prefer short, immediately observable divergences on some layouts.
        if rng.random() < 0.55:
            near = np.minimum(back[choices, 0], back[choices, 1])
            lag = np.where(back[choices, 0] == back[choices, 1], 2 * near + 1, near + 1)
            choices = choices[lag == lag.min()]
        single.append(a)
        bar.append(b)
        tracks.append(rng.choice(choices))
    idx = np.array(tracks)
    return (
        np.array(single),
        np.array(bar),
        laneset[idx],
        front[idx].astype(int),
        back[idx].astype(int),
    )


def histories(track, front, back, rng):
    """Reverse independent 1-D periodic orbits to get legal initial states, then simulate forward."""
    n = len(track)
    dest = track[:, :2]
    direction = track[:, 2]
    lag = np.arange(65, dtype=int)[None, :, None]
    stride = np.array([-8, 8, -1, 1])[direction, None, None]

    def trajectory(rear, ahead):
        length = rear + ahead
        offset = length - np.abs((rear - lag) % (2 * length) - length) - rear
        return (dest[:, None] + stride * offset).astype(np.uint8)

    singles = trajectory(back[:, None], front[:, None])
    bars = trajectory(back.min(1)[:, None, None], 0)
    different = (singles != bars).any(-1)
    cue = different.argmax(1)
    if not (different.any(1).all() and (cue >= 3).all()):
        raise AssertionError("Missing evidence before common approach")
    # No knowledge of sampled training anchors. Mix brief observations with long histories.
    kind = rng.random(n)
    t = np.where(
        kind < 0.24,
        cue,
        np.where(
            kind < 0.52, cue + rng.integers(1, 10, n), rng.integers(np.maximum(cue, 10), 64)
        ),
    )
    return singles, bars, cue, t


def weighted_choice(weight, rng):
    total = weight.sum(axis=1)
    if np.any(total <= 0):
        raise ArithmeticError("No feasible camera path")
    # Direct inverse CDF, including rows with leading zeroes.
    c = weight.cumsum(1, dtype=np.float64)
    return (c <= (rng.random(len(c)) * c[:, -1])[:, None]).sum(1)


def cameras(blocked, singles, bars, cue, t, rng):
    """Condition a random walk on a visible cue and a shared later view.

    Solve over 256 public robot poses. For each matched pair the same complete
    camera trajectory (including the future action plan) goes to both branches.
    No planning signal, special pixels or target fields enter the model.
    """
    n, end = len(t), int(t.max())
    ids = np.arange(n)
    vis = w.FOV.reshape(256, 64).T
    cells = np.arange(64)
    nxt = w.NEXT[:64, :4]
    moved = np.where(blocked[:, nxt], cells[None, :, None], nxt)
    target = moved.astype(int) + 64 * np.arange(4)
    wait = rng.choice([0.20, 0.40, 0.60], size=(n, 1), p=[0.55, 0.2, 0.25])
    move = (1 - wait) / 4
    view_mode = rng.random(n)
    # Most tapes show the entire approach. Some lose sight just before the split.
    back = np.ones((end + 1, n, 256), np.float32)
    for j in range(end, -1, -1):
        v = back[j]
        if j < end:
            future = back[j + 1]
            by_position = future[ids[:, None, None], target].sum(-1)
            v.reshape(n, 4, 64)[:] = (move * by_position)[:, None, :] + wait[
                :, :, None
            ] * future.reshape(n, 4, 64)
        k = t - j
        must = (
            (k == cue)
            | (k == 2)
            | ((k == 1) & (view_mode < 0.93))
            | ((k == 0) & (view_mode < 0.77))
        )
        use = np.flatnonzero(must)
        if len(use):
            pts = singles[use, k[use]]
            v[use] *= vis[pts[:, 0]] & vis[pts[:, 1]]
            other = bars[use, k[use]]
            v[use] *= vis[other[:, 0]] & vis[other[:, 1]]
    start = back[0]
    start.reshape(n, 4, 64)[:] *= ~blocked[:, None, :64]
    initial = np.concatenate([singles[ids, t], bars[ids, t]], axis=1)
    start[ids[:, None, None], initial[:, :, None] + 64 * np.arange(4)] = 0
    valid = start.sum(1) > 0
    start[~valid, 0] = 1
    state = weighted_choice(start, rng)
    origin, face = state % 64, state // 64
    commands = np.empty((n, ds.FRAMES - 1), np.uint8)
    for j in range(ds.FRAMES - 1):
        if j < end:
            choices = np.column_stack([target[ids, state % 64], state])
            q = back[j + 1][ids[:, None], choices].astype(float)
            q[:, :4] *= move
            q[:, 4:] *= wait
            q[~valid, 4] = 1
            action = weighted_choice(q, rng)
            state = choices[ids, action]
        else:
            action = np.where(rng.random(n) < wait[:, 0], w.WAIT, rng.integers(4, size=n))
        commands[:, j] = action
    return origin, face, commands, valid


def copy_rows(pub, gt, rows, new_pub, new_gt):
    for src, dst in ((new_pub, pub), (new_gt, gt)):
        for key, vals in src.items():
            if key not in ("wall", "map_id"):
                dst[key][rows] = vals


def add_approaches(pub, gt, tags, rng, quota):
    singles, bars, track, front, back = select_tracks(pub, gt, rng, quota)
    single_path, bar_path, cue, t = histories(track, front, back, rng)
    blocked = w.wall_table(pub["wall"])[pub["map_id"][singles]]
    bot = np.empty(len(t), np.uint8)
    face = np.empty_like(bot)
    cmd = np.empty((len(t), ds.FRAMES - 1), np.uint8)
    pending = np.arange(len(t))
    for attempt in range(5):
        retry = []
        for begin in range(0, len(pending), 256):
            ids = pending[begin : begin + 256]
            start, rot, actions, valid = cameras(
                blocked[ids], single_path[ids], bar_path[ids], cue[ids], t[ids], rng
            )
            bot[ids], face[ids], cmd[ids] = start, rot, actions
            retry.extend(ids[~valid])
        pending = np.asarray(retry, int)
        if not len(pending):
            break
        t[pending] = rng.integers(cue[pending] + 1, 64)
    if len(pending):
        raise ArithmeticError(f"{len(pending)} histories without a feasible view")

    for label, rows, paths in [(1, singles, single_path), (2, bars, bar_path)]:
        i = np.flatnonzero(rows >= 0)
        rows = rows[i]
        shape = gt["shape"][rows]
        pos = paths[i, t[i]].copy()
        diff = pos.astype(int) - paths[i, t[i] + 1]
        d = np.where(diff == -8, 0, np.where(diff == 8, 1, np.where(diff == -1, 2, 3))).astype(
            np.uint8
        )
        if label == 2:
            pos[:, 1], d[:, 1] = 64, w.NA
        else:
            flip = rng.random(len(rows)) < 0.5
            pos[flip] = pos[flip, ::-1]
            d[flip] = d[flip, ::-1]
        pp, gg = regular.rollout(
            pub["wall"], pub["map_id"][rows], bot[i], shape, pos, d, cmd[i], face[i]
        )
        copy_rows(pub, gt, rows, pp, gg)
        tags["kind"][rows] = label
        tags["event"][rows] = t[i]
        tags["cue"][rows] = t[i] - cue[i]
    paired = bars >= 0
    tags["mate"][singles[paired]] = bars[paired]
    tags["mate"][bars[paired]] = singles[paired]


def add_conflicts(pub, gt, tags, rng, quota):
    """Mine ordinary trajectories with observed, physically simulated interactions."""
    pool = np.flatnonzero((gt["shape"][:, 1] > 0) & (tags["kind"] == 0))
    need = quota[3]
    for trial in range(36):
        if need == 0:
            return
        # Keep original geometry, shape slots, robot and all robot actions.
        rows = rng.choice(pool, min(len(pool), max(6000, int(2.5 * need))), replace=False)
        mid = pub["map_id"][rows]
        shapes = gt["shape"][rows]
        n = len(rows)
        block = w.wall_table(pub["wall"][mid])
        robot = pub["robot"][rows, 0]
        block[np.arange(n), robot] = True
        pos = np.empty((n, 2), np.uint8)
        todo = np.arange(n)
        for _ in range(200):
            prop = rng.integers(64, size=(len(todo), 2), dtype=np.uint8)
            ok = w.legal(block[todo], prop, shapes[todo]).all(1) & ~w.overlapping(
                w.cells(prop, shapes[todo])
            )
            pos[todo[ok]] = prop[ok]
            todo = todo[~ok]
            if not len(todo):
                break
        if len(todo):
            raise ValueError("Cannot place conflict candidates")
        d = rng.integers(4, size=(n, 2), dtype=np.uint8)
        pp, gg = regular.rollout(
            pub["wall"],
            mid,
            robot,
            shapes,
            pos,
            d,
            pub["actions"][rows],
            pub["facing"][rows, 0],
        )
        # Keep diverse crossing, edge-swap, and simultaneous destination cases.
        body = w.cells(gg["anchor"][:, :64], shapes[:, None, :])
        visible = np.concatenate(
            [
                w.FOV[pp["facing"][:, :64], pp["robot"][:, :64]],
                np.zeros((n, 64, 1), dtype=bool),
            ],
            axis=-1,
        )
        seen = np.take_along_axis(visible[:, :, None, :], body, axis=-1).any(-1)
        known = np.maximum.accumulate(seen, 1).all(-1)
        event = (gg["conflict"][:, 1:65] != 0) & known
        event[:, :2] = False
        keep = np.flatnonzero(event.any(1) & (gg["conflict"][:, 1:] == 0).any(1))[:need]
        chosen = rows[keep]
        if len(chosen):
            copy_rows(
                pub,
                gt,
                chosen,
                {k: v[keep] for k, v in pp.items() if k not in ("wall", "map_id")},
                {k: v[keep] for k, v in gg.items()},
            )
            tags["kind"][chosen] = 3
            tags["event"][chosen] = event[keep].argmax(1)
            pool = pool[tags["kind"][pool] == 0]
            need -= len(chosen)
    if need:
        raise RuntimeError(f"Still missing {need} interactions")


def augment(pub, gt, quota, seed):
    tags = dict(kind=np.zeros(len(gt["shape"]), np.uint8))
    tags.update({k: np.full(len(tags["kind"]), -1, np.int32) for k in ("cue", "event", "mate")})
    a, b = np.random.SeedSequence(seed).spawn(2)
    add_approaches(pub, gt, tags, np.random.default_rng(a), quota)
    add_conflicts(pub, gt, tags, np.random.default_rng(b), quota)
    if tuple(np.bincount(tags["kind"])) != quota:
        raise AssertionError("Wrong mix")
    return tags
