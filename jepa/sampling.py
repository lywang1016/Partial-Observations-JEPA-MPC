"""Build K1 variable-body episodes plus evaluation-only paired histories."""

from __future__ import annotations

import numpy as np

from jepa import data as ds
from jepa import world as w

ROOTS = 8
DEFAULT_SEED = 42


def stream(seed, split, part):
    return np.random.default_rng([seed, split, part])


def maps(count, rng, seen):
    out = []
    while len(out) < count:
        wall = w.static_map(rng)
        key = w.canonical(wall)
        if key not in seen:
            seen.add(key)
            out.append(wall)
    return np.stack(out)


def free_cells(blocked, rng, exclude=None):
    """Uniform among allowed cells in every row."""
    c = np.empty(len(blocked), np.uint8)
    rows = np.arange(len(c))
    while len(rows):
        candidate = rng.integers(64, size=len(rows), dtype=np.uint8)
        c[rows] = candidate
        reject = blocked[rows, candidate]
        if exclude is not None:
            reject |= candidate == exclude[rows]
        rows = rows[reject]
    return c


def robot_tape(blocked, start, rng):
    """Four random, two slow and two exploring walks per map. No obstacle inputs."""
    n = len(start)
    steps = ds.FRAMES - 1
    robot = np.empty((n, ds.FRAMES), np.uint8)
    robot[:, 0] = start
    commands = rng.integers(5, size=(n, steps), dtype=np.uint8)
    slow = np.flatnonzero(np.isin(np.arange(n) % ROOTS, [4, 5]))
    explore = np.flatnonzero(np.arange(n) % ROOTS >= 6)
    # Uniform actions already wait 20% of the time. Extra pauses raise this to 60%.
    commands[slow] = np.where(rng.random((len(slow), steps)) < 0.5, w.WAIT, commands[slow])
    for t in range(steps):
        neighbors = w.NEXT[robot[explore, t], :4]
        legal = ~blocked[explore[:, None], neighbors]
        if t:
            back = neighbors == robot[explore, t - 1, None]
            legal &= ~(back & (legal.sum(1) > 1)[:, None])
        weights = rng.random(legal.shape)
        commands[explore, t] = np.where(legal, weights, -1.0).argmax(1)
        robot[:, t + 1] = w.robot_step(blocked, robot[:, t], commands[:, t])
    return commands, robot


def rollout(walls, mid, start, shape, anchor0, heading0, actions, initial_facing):
    n = len(mid)
    blocked = w.wall_table(walls[mid])
    robot = np.empty((n, ds.FRAMES), np.uint8)
    facing = np.empty_like(robot)
    anchor = np.empty((n, ds.FRAMES, 2), np.uint8)
    heading = np.empty_like(anchor)
    motion = np.full_like(anchor, w.NA)
    reflected = np.zeros_like(anchor, bool)
    conflict = np.zeros_like(robot)
    collision = np.zeros_like(robot)
    robot[:, 0], facing[:, 0], anchor[:, 0], heading[:, 0] = (
        start,
        initial_facing,
        anchor0,
        heading0,
    )
    for t in range(1, ds.FRAMES):
        (
            robot[:, t],
            anchor[:, t],
            heading[:, t],
            motion[:, t],
            reflected[:, t],
            conflict[:, t],
            collision[:, t],
            facing[:, t],
        ) = w.step(
            blocked,
            robot[:, t - 1],
            anchor[:, t - 1],
            shape,
            heading[:, t - 1],
            actions[:, t - 1],
            facing[:, t - 1],
        )
    observed = w.observe(robot, w.footprint(anchor, shape[:, None, :]), facing)
    return dict(
        wall=walls, map_id=mid, robot=robot, actions=actions, facing=facing, observed=observed
    ), dict(
        anchor=anchor,
        shape=shape,
        heading=heading,
        motion=motion,
        reflected=reflected,
        conflict=conflict,
        collision=collision,
    )


def camera_seed(seed, split):
    return 20261217 if seed == DEFAULT_SEED and split == 2 else [seed, split, 7]


def episodes(walls, seed, split):
    mid = np.repeat(np.arange(len(walls), dtype=np.int32), ROOTS)
    n = len(mid)
    blocked = w.wall_table(walls[mid])
    bot = free_cells(blocked, stream(seed, split, 1))
    commands, expected = robot_tape(blocked, bot, stream(seed, split, 4))
    face = np.random.default_rng(camera_seed(seed, split)).integers(4, size=n)
    rng = stream(seed, split, 8)
    count = rng.integers(1, 3, size=n)
    shape = rng.choice(4, (n, 2), p=w.SHAPE_PRIOR).astype(np.uint8)
    shape[count == 1, 1] = 0
    heading = rng.integers(4, size=(n, 2), dtype=np.uint8)
    heading[shape == 0] = w.NA
    # Uniform JOINT placement, conditional on the chosen number and shapes.
    # Reject both anchors together. Never resample count, size or orientation.
    blocked[np.arange(n), bot] = True
    anchor = np.empty((n, 2), np.uint8)
    ids = np.arange(n)
    for _ in range(500):
        ss = shape[ids]
        cand = rng.integers(64, size=ss.shape, dtype=np.uint8)
        cand[ss == 0] = w.PAD
        ok = w.legal(blocked[ids], cand, ss).all(-1) & ~w.overlapping(w.cells(cand, ss))
        anchor[ids[ok]] = cand[ok]
        ids = ids[~ok]
        if not len(ids):
            break
    else:
        raise RuntimeError("Infeasible placement")
    pub, gt = rollout(walls, mid, bot, shape, anchor, heading, commands, face)
    if not np.array_equal(pub["robot"], expected):
        raise AssertionError("Nonpublic robot dynamics")
    return pub, gt


def connected(wall):
    free = set(np.flatnonzero(~wall.ravel().astype(bool)).tolist())
    stack = [free.pop()]
    while stack:
        pos = stack.pop()
        for other in w.NEXT[pos, :4]:
            if int(other) in free:
                free.remove(int(other))
                stack.append(int(other))
    return not free


def template(k):
    # Each pair has common robot pose, command history, current sensor packet
    # and H10 plan. The suffix from start through the anchor is indistinguishable.
    if k == 0:
        return (
            (2, 3),
            [w.UP, w.WAIT, w.WAIT],
            [[((3, 1), 1, w.DOWN)], [((3, 1), 1, w.DOWN), ((4, 4), 1, w.DOWN)]],
            2,
            (4, 7),
            [],
            [(3, y) for y in range(5)] + [(4, y) for y in range(3, 8)] + [(2, 2), (1, 3)],
        )
    if k == 1:
        return (
            (2, 3),
            [w.WAIT] * 2,
            [[((2, 2), 2, w.RIGHT)], [((2, 2), 1, w.RIGHT)]],
            2,
            (5, 2),
            [],
            [(x, 2) for x in range(2, 6)],
        )
    # Bar and independent singles converge from distinct pasts. The wall above
    # forces the bar to bounce together. The wall below tests the next response.
    return (
        (2, 2),
        [w.WAIT] * (2 if k == 2 else 3),
        [[((3, 3), 2, w.UP)], [((3, 3), 1, w.UP), ((4, 1), 1, w.DOWN)]],
        1,
        (4, 5),
        [(3, 1), (3, 5)],
        [(x, y) for x in (3, 4) for y in (2, 3, 4)] + [(4, 1), (4, 5)],
    )


def approach(versions, r, wall, loc, turn, rng, steps):
    """Build a shared earlier camera sweep on the paired map.

    The two moving lanes in tasks 0 and 2 are parallel. Single objects and
    rigid bars have a periodic one-dimensional orbit. Invert that orbit and
    verify the entire forward replay later, including all common pixels.
    """

    def valid(point, size):
        x, y = point
        for i in range(size):
            p = loc((x + i, y), strict=True)
            if p == 64 or wall.flat[p]:
                return False
        return True

    def back(point, h):
        x, y = point
        dx, dy = w.DELTA[h]
        return x - dx, y - dy

    if not steps:
        return versions, loc(r), turn(w.RIGHT), []
    earlier = []
    forbidden = set()
    for bodies in versions:
        group = []
        for p, size, h in bodies:
            for _ in range(steps):
                p = back(p, h)
                if not valid(p, size):
                    raise RuntimeError("Infeasible prefix")
                if not valid(back(p, h), size):
                    h ^= 1
            group.append((p, size, h))
            for i in range(size):
                forbidden.add(loc((p[0] + i, p[1])))
        earlier.append(group)
    # Robot actions use only geometry. Reject a t0 overlap in either branch.
    for _ in range(100):
        route = [loc(r)]
        commands = []
        for i in range(steps):
            z = route[-1]
            candidates = [
                a for a, cell in enumerate(w.NEXT[z, :4]) if cell != 64 and not wall.flat[cell]
            ]
            if not i:
                d = turn(w.LEFT)
            else:
                moves = [a for a in candidates if int(w.NEXT[z, a]) not in route[-6:]]
                d = int(rng.choice(moves or candidates))
            route.append(int(w.NEXT[z, d]))
            commands.append(d ^ 1)
        if route[-1] not in forbidden:
            return earlier, route[-1], int(rng.integers(4)), commands[::-1]
    raise RuntimeError("No joint initial robot pose")


def challenge(count, seed, seen):
    rng = stream(seed, 3, 9)
    walls = []
    initial = []
    meta = []
    for k in range(4):
        r, prefix, versions, start, probe, barriers, free = template(k)
        if k == 2:
            free = free + [(4, 0), (1, 2)]
        steps = 24 if k in (0, 2) else 0
        xy = np.array(free + barriers + [r])
        for j in range(count):
            # Rotate and reflect all geometry and actions, plus a random translation.
            d4 = (j + k) % 8
            dx, dy = rng.integers(-xy.min(0), 8 - xy.max(0))

            def loc(p, strict=False):
                x, y = p[0] + dx, p[1] + dy
                if strict and not (0 <= x < 8 and 0 <= y < 8):
                    return 64
                if d4 >= 4:
                    x = 7 - x
                for _ in range(d4 % 4):
                    x, y = 7 - y, x
                return int(8 * y + x)

            def turn(a):
                if d4 >= 4 and a in (2, 3):
                    a ^= 1
                for _ in range(d4 % 4):
                    a = (3, 2, 0, 1, 4)[a]
                return a

            for _ in range(1000):
                wall = w.static_map(rng)
                wall.flat[[loc(x) for x in free + [r]]] = 0
                for xy0 in barriers:
                    wall.flat[loc(xy0)] = 1
                key = w.canonical(wall)
                if 2 <= wall.sum() <= 16 and key not in seen and connected(wall):
                    seen.add(key)
                    walls.append(wall)
                    break
            else:
                raise RuntimeError("Cannot construct an independent challenge layout")
            actions = rng.integers(5, size=ds.FRAMES - 1, dtype=np.uint8)
            earlier, bot, face, commands = approach(versions, r, wall, loc, turn, rng, steps)
            actions[: steps + len(prefix)] = commands + [turn(a) for a in prefix]
            for group in earlier:
                shape = [0, 0]
                anchor = [64, 64]
                heading = [255, 255]
                for i, (pt, size, h) in enumerate(group):
                    left = loc(pt)
                    right = loc((pt[0] + 1, pt[1])) if size == 2 else left
                    shape[i] = 1 if size == 1 else 2 if abs(right - left) == 1 else 3
                    anchor[i] = min(left, right)
                    heading[i] = turn(h)
                initial.append((bot, shape, anchor, heading, actions, face))
            meta.append((k, steps + len(prefix), steps + start, loc(probe)))
    n = len(walls)
    initial = [np.asarray(x, np.uint8) for x in zip(*initial)]
    pub, gt = rollout(np.stack(walls), np.repeat(np.arange(n, dtype=np.int32), 2), *initial)
    index = dict(zip(("task", "anchor", "start", "probe"), np.array(meta, np.uint8).T))
    index["rows"] = np.arange(n * 2, dtype=np.int32).reshape(n, 2)
    return pub, gt, index


def save(folder, name, pub, truth, pairs=None):
    root = folder / name
    root.mkdir()
    members = {"inputs.npz": pub, "labels.npz": truth}
    if pairs is not None:
        members["pairs.npz"] = pairs
    sha = {}
    for filename, fields in members.items():
        np.savez_compressed(root / filename, **fields)
        sha[filename] = ds.digest(root / filename)
    return {"maps": len(pub["wall"]), "episodes": len(pub["robot"]), "sha256": sha}
