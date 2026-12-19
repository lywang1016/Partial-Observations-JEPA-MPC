"""World coordinates are fixed. Cell = 8*y + x. Positive y points down."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

N, PIX, RADIUS = 8, 4, 2
UP, DOWN, LEFT, RIGHT, WAIT = range(5)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT", "WAIT")
PAD = 64  # invisible in sensor records, out of bounds in the transition table
EMPTY, UNKNOWN, WALL, DYNAMIC, ROBOT = 0, 42, 85, 170, 255
PALETTE = {
    "visible_free": EMPTY,
    "unknown_free": UNKNOWN,
    "wall": WALL,
    "visible_obstacle": DYNAMIC,
    "robot": ROBOT,
}
DELTA = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))
NEXT = np.full((65, 5), PAD, np.uint8)
for i in range(64):
    for j, (dx, dy) in enumerate(DELTA):
        x, y = i % 8 + dx, i // 8 + dy
        if 0 <= x < 8 and 0 <= y < 8:
            NEXT[i, j] = y * 8 + x

_ids = np.arange(64)
_SQUARE = (
    np.maximum(
        np.abs(_ids[:, None] // 8 - _ids[None, :] // 8),
        np.abs(_ids[:, None] % 8 - _ids[None, :] % 8),
    )
    <= RADIUS
)


# [camera heading, robot cell, candidate cell]. Keep the lateral line through
# the robot, plus the next two rows. Static walls are known and cast no shadow.
_xy = np.column_stack((_ids % 8, _ids // 8))
_d = _xy[None, :, :] - _xy[:, None, :]
_forward = np.einsum("rcj,dj->drc", _d, np.asarray(DELTA[:4]))
FOV = _SQUARE[None] & (_forward >= 0)
SENSOR = "world_front_depth_0_2_lateral_2_no_shadow_v1"

# Heading stays explicit at corners where two masks can coincide. Nine white
# pixels per robot patch, leaving seven sensor pixels even during a contact.
_UP_MARK = np.array([[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 0], [0, 1, 0, 0]], bool)
_MARK = np.stack([np.rot90(_UP_MARK, k) for k in (0, 2, 1, 3)])


def update_facing(facing, command):
    """An absolute movement command turns the camera even when motion fails."""
    return np.where(command == WAIT, facing, command).astype(np.uint8)


def static_map(rng):
    """Sample 2..4 connected groups of size 1..4."""
    cells = set(range(64))

    def pick(s):
        return sorted(s)[int(rng.integers(len(s)))]

    for _ in range(1000):
        remain = cells.copy()
        for _ in range(int(rng.integers(2, 5))):
            size = int(rng.integers(1, 5))
            g = {pick(remain)}
            while len(g) < size:
                b = {int(v) for i in g for v in NEXT[i, :4]} & (remain - g)
                if not b:
                    break
                g.add(pick(b))
            if len(g) != size:
                break
            remain -= g
        else:
            todo = [min(remain)]
            seen = set(todo)
            while todo:
                for v in NEXT[todo.pop(), :4]:
                    w = int(v)
                    if w in remain and w not in seen:
                        todo.append(w)
                        seen.add(w)
            if seen == remain:
                wall = np.zeros(64, np.uint8)
                wall[list(cells - remain)] = 1
                return wall.reshape(8, 8)
    raise RuntimeError("Map generation failed")


def canonical(wall):
    """Reject a duplicated static layout under any grid symmetry."""
    return min(np.rot90(q, k).tobytes() for k in range(4) for q in (wall, wall[:, ::-1]))


def wall_table(wall):
    w = np.asarray(wall)
    if w.ndim != 3 or w.shape[1:] != (8, 8):
        raise ValueError("Expected [B,8,8] walls")
    return np.column_stack((w.reshape(-1, 64), np.ones(len(w), np.uint8))).astype(bool)


def robot_step(blocked, robot, command):
    dest = NEXT[robot, command]
    return np.where(blocked[np.arange(len(robot)), dest], robot, dest).astype(np.uint8)


# Shape and identity live inside the simulator and the label archive only.
ABSENT, SINGLE, HORIZONTAL, VERTICAL = range(4)
NA = 255
TAIL = np.full((4, 65), PAD, np.uint8)
TAIL[HORIZONTAL] = NEXT[:, RIGHT]
TAIL[VERTICAL] = NEXT[:, DOWN]
SHAPE_PRIOR = (0.0, 0.5, 0.25, 0.25)


def cells(anchor, shape):
    """Leading dimensions followed by object, then slot. Anchor is leftmost/topmost."""
    return np.stack([anchor, TAIL[shape, anchor]], -1)


def footprint(anchor, shape):
    return cells(anchor, shape).reshape(*anchor.shape[:-1], 4)


def legal(blocked, anchor, shape):
    row = np.arange(len(anchor))[:, None]
    tail = TAIL[shape, anchor]
    return (shape == 0) | (~blocked[row, anchor] & ((shape == 1) | ~blocked[row, tail]))


def overlapping(body):
    a = body[:, 0, :, None]
    b = body[:, 1, None, :]
    return ((a == b) & (a < PAD)).any((1, 2))


def obstacle_step(blocked, anchor, shape, heading):
    """One rigid translation per body. Up/down and left/right are XOR pairs.
    Wall reflections precede symmetric body conflicts. Vacated cells are legal
    unless two constituent cells traverse the same edge in opposite directions.
    """
    live = shape != ABSENT
    h = np.where(live, heading, UP).astype(np.uint8)
    bounce = live & ~legal(blocked, NEXT[anchor, h], shape)
    h ^= bounce.astype(np.uint8)
    dst = NEXT[anchor, h]
    dst = np.where(legal(blocked, dst, shape), dst, anchor)
    old = cells(anchor, shape)
    new = cells(dst, shape)
    vertex = overlapping(new)
    a, b = old[:, 0, :, None], old[:, 1, None, :]
    na, nb = new[:, 0, :, None], new[:, 1, None, :]
    edge = ((a < PAD) & (b < PAD) & (a == nb) & (b == na)).any((1, 2))
    conflict = vertex.astype(np.uint8) + 2 * edge.astype(np.uint8)
    hold = (conflict != 0)[:, None]
    dst = np.where(hold, anchor, dst)
    h = np.where(live, h ^ hold.astype(np.uint8), NA).astype(np.uint8)
    motion = np.where(live, np.where(dst == anchor, WAIT, h), NA).astype(np.uint8)
    return dst, h, motion, bounce, conflict


class Transition(NamedTuple):
    robot: np.ndarray
    anchor: np.ndarray
    heading: np.ndarray
    motion: np.ndarray
    reflected: np.ndarray
    conflict: np.ndarray
    collision: np.ndarray
    facing: np.ndarray


def step(blocked, robot, anchor, shape, heading, command, facing):
    dst = robot_step(blocked, robot, command)
    q, h, m, b, k = obstacle_step(blocked, anchor, shape, heading)
    old = footprint(anchor, shape)
    new = footprint(q, shape)
    vertex = (dst[:, None] == new).any(-1)
    swap = (dst != robot) & ((dst[:, None] == old) & (robot[:, None] == new)).any(-1)
    collision = vertex.astype(np.uint8) + 2 * swap.astype(np.uint8)
    return Transition(dst, q, h, m, b, k, collision, update_facing(facing, command))


def observe(robot, cell, facing):
    """Erase identity, shape, hidden locations and slot order."""
    visible = (cell < PAD) & FOV[facing[..., None], robot[..., None], np.minimum(cell, 63)]
    return np.sort(np.where(visible, cell, PAD).astype(np.uint8), axis=-1)


def render(walls, robot, observed, facing, *, with_mask=True):
    """Public sensor data only -> [B,T,C,32,32] uint8, C=1 or 2.

    Channel 0 is the grayscale frame. Channel 1 is the geometric field of view
    (255 inside, 0 outside, including walls). A visible obstacle under the robot
    remains visible at the boundary of its 4x4 patch.
    """
    robot = np.asarray(robot)
    observed = np.asarray(observed)
    if (
        robot.ndim != 2
        or observed.shape != (*robot.shape, 4)
        or walls.shape != (len(robot), 8, 8)
    ):
        raise ValueError("Expected walls [B,8,8], robot [B,T] and detections [B,T,4]")
    if np.any((robot < 0) | (robot >= 64)) or np.any((observed < 0) | (observed > PAD)):
        raise ValueError("Bad sensor record")
    n, t = robot.shape
    facing = np.asarray(facing)
    if (
        facing.shape != robot.shape
        or not np.issubdtype(facing.dtype, np.integer)
        or np.any((facing < 0) | (facing > 3))
    ):
        raise ValueError("Expected one valid robot heading per frame")
    fov = FOV[facing, robot]
    tiles = np.where(fov, EMPTY, UNKNOWN).astype(np.uint8)
    tiles = np.where(walls.reshape(n, 1, 64).astype(bool), WALL, tiles).astype(np.uint8)
    if np.any((observed[..., :-1] >= observed[..., 1:]) & (observed[..., 1:] != PAD)):
        raise ValueError("Duplicated visible cell")
    r, k, j = np.nonzero(observed != PAD)
    target = observed[r, k, j]
    if np.any(tiles[r, k, target] != EMPTY):
        raise ValueError("Detection outside the field of view or on a wall")
    tiles[r, k, target] = DYNAMIC

    def expand(q):
        return q.reshape(n, t, 8, 8).repeat(PIX, axis=2).repeat(PIX, axis=3)

    image = expand(tiles)
    row = np.arange(n)[:, None]
    time = np.arange(t)[None, :]
    top = (robot // 8) * PIX
    left = (robot % 8) * PIX
    for dy in range(PIX):
        for dx in range(PIX):
            ind = (row, time, top + dy, left + dx)
            image[ind] = np.where(_MARK[facing, dy, dx], ROBOT, image[ind])
    if not with_mask:
        return image[:, :, None]
    mask = expand(fov.astype(np.uint8) * 255)
    return np.stack((image, mask), axis=2)
