"""The simulator owns rigid bodies. The inference boundary is PublicFrame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa import world as w


def number(x, limit):
    return type(x) is int and 0 <= x < limit


def tiles(body):
    p, _, shape = body
    if p < 0:
        return ()
    if shape == w.SINGLE:
        return (p,)
    return (p, int(w.TAIL[shape, p]))


def occupied(bodies):
    return tuple(p for obj in bodies for p in tiles(obj))


@dataclass(frozen=True)
class Scene:
    name: str
    walls: tuple[int, ...]
    robot: int
    face: int
    goal: int
    objects: tuple[tuple[int, int, int], ...]  # anchor, heading, fixed shape
    prefix: tuple[int, ...] = ()
    pair: str = ""
    probe: int | None = None
    cut: int = 0

    def grid(self):
        wall = np.zeros(64, np.uint8)
        wall[list(self.walls)] = 1
        return wall.reshape(8, 8)

    def validate(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 100:
            raise ValueError("Please give the scene a short name.")
        if not isinstance(self.pair, str) or (
            self.probe is not None and not number(self.probe, 64)
        ):
            raise ValueError("Invalid scene marker.")
        if not all(number(i, 64) for i in self.walls) or len(set(self.walls)) != len(
            self.walls
        ):
            raise ValueError("Invalid wall cells.")
        if not number(self.face, 4) or not number(self.robot, 64) or not number(self.goal, 64):
            raise ValueError("Place the robot and a goal.")
        if not 1 <= len(self.objects) <= 2 or any(len(o) != 3 for o in self.objects):
            raise ValueError("Place one or two moving bodies.")
        if any(
            not number(p, 64) or not number(h, 4) or not number(k, 4) or k == 0
            for p, h, k in self.objects
        ):
            raise ValueError("Choose valid bodies and directions.")
        if (
            len(self.prefix) > 73
            or not all(number(a, 5) for a in self.prefix)
            or not number(self.cut, len(self.prefix) + 1)
        ):
            raise ValueError("Invalid episode history.")
        occ = occupied(self.objects)
        if 64 in occ or any(p in self.walls for p in (self.robot, self.goal, *occ)):
            raise ValueError("Keep every cell of each body on free space.")
        if len(set(occ)) != len(occ) or self.robot in occ or self.robot == self.goal:
            raise ValueError("Separate all starting bodies, robot and goal.")
        if not self.prefix and self.goal in occ:
            raise ValueError("Place the goal on an empty cell.")
        d = distance(self.grid(), self.goal)
        if np.any(d[self.grid().ravel() == 0] >= 1000):
            raise ValueError("Connect all free cells using four-way moves.")
        return self


def geometry(wall):
    block = w.wall_table(wall[None])[0]
    target = w.NEXT[:64]
    return np.where(block[target], np.arange(64)[:, None], target)


def distance(wall, goal):
    dest = geometry(wall)
    dist = np.full(64, 1000, int)
    dist[goal] = 0
    for _ in range(64):
        nxt = np.minimum(dist, 1 + dist[dest].min(1))
        if np.array_equal(nxt, dist):
            break
        dist = nxt
    return dist


@dataclass(frozen=True)
class PublicFrame:
    wall: np.ndarray
    robot: int
    face: int
    observed: tuple[int, ...]
    image: np.ndarray


@dataclass(frozen=True)
class State:
    robot: int
    face: int
    objects: tuple[tuple[int, int, int], ...]
    contact: int = 0
    conflict: int = 0
    reflected: bool = False

    @classmethod
    def start(cls, s):
        return cls(s.robot, s.face, s.objects)

    def bodies(self):
        row = self.objects + ((w.PAD, w.NA, w.ABSENT),) * (2 - len(self.objects))
        a, h, k = np.asarray([row], np.uint8).transpose(2, 0, 1)
        return a, k, h

    def advance(self, wall, command):
        q = w.step(
            w.wall_table(wall[None]), u(self.robot), *self.bodies(), u(command), u(self.face)
        )
        return State(
            int(q.robot[0]),
            int(q.facing[0]),
            tuple(
                (int(q.anchor[0, i]), int(q.heading[0, i]), o[2])
                for i, o in enumerate(self.objects)
            ),
            int(q.collision[0]),
            int(q.conflict[0]),
            bool(q.reflected.any()),
        )

    def sense(self, wall):
        r, f = u(self.robot), u(self.face)
        a, k, _ = self.bodies()
        seen = w.observe(r, w.footprint(a, k), f)
        image = w.render(wall[None], r[:, None], seen[:, None, :], f[:, None])[0, 0]
        return PublicFrame(wall, self.robot, self.face, tuple(map(int, seen[0])), image)


def u(k):
    return np.array([k], np.uint8)


def random_scene(seed):
    """Sample sizes first, then reject illegal joint placements as in training."""
    rng = np.random.default_rng(seed)
    grid = w.static_map(rng)
    free = np.flatnonzero(grid.ravel() == 0)
    r = int(rng.choice(free))
    face = int(rng.integers(4))
    n = int(rng.integers(1, 3))
    kinds = rng.choice(4, n, p=w.SHAPE_PRIOR)
    headings = rng.integers(4, size=n)
    for _ in range(1000):
        objs = tuple(
            (int(p), int(h), int(k)) for p, h, k in zip(rng.choice(free, n), headings, kinds)
        )
        occ = occupied(objs)
        if len(set(occ)) == len(occ) and all(p in free and p != r for p in occ):
            break
    else:
        raise ValueError("Could not place bodies.")
    d = distance(grid, r)
    candidates = free[~np.isin(free, [r, *occ])]
    far = candidates[d[candidates] >= 6]
    return Scene(
        f"Random  /  {seed}",
        tuple(map(int, np.flatnonzero(grid))),
        r,
        face,
        int(rng.choice(far if len(far) else candidates)),
        objs,
    ).validate()
