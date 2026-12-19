"""Generate the GUI-only memory and empty-view demonstrations from public seeds."""

import numpy as np

from jepa import data as ds
from jepa import world as w
from jepa.sampling import DEFAULT_SEED, connected, free_cells, stream

from .world import distance

# Probe selection for the fixed two-single-body diagnostic. Only row, time
# and query cell are specified. Recreate the world from seeds and test layouts.
EMPTY_PROBES = (
    (849, 1, 13),
    (507, 1, 36),
    (1085, 1, 35),
    (1100, 1, 34),
    (1448, 1, 20),
    (1528, 1, 43),
    (2130, 1, 39),
    (2216, 1, 50),
    (2493, 1, 4),
    (2786, 1, 31),
    (2859, 1, 26),
    (3899, 1, 35),
    (3912, 1, 16),
    (225, 2, 16),
    (420, 2, 40),
    (1514, 2, 37),
    (2344, 2, 41),
    (2921, 2, 45),
    (3165, 2, 62),
    (3338, 2, 47),
    (3585, 2, 27),
    (3593, 2, 58),
    (3856, 2, 30),
    (82, 3, 9),
    (1264, 3, 22),
    (1497, 3, 50),
    (2552, 3, 28),
    (3371, 3, 37),
    (3387, 3, 46),
    (196, 4, 4),
    (1320, 4, 22),
    (1752, 4, 6),
    (3250, 4, 20),
    (3473, 4, 43),
    (209, 5, 16),
    (730, 5, 25),
    (1320, 5, 60),
    (1337, 5, 30),
    (1852, 5, 38),
    (2240, 5, 50),
    (2648, 5, 40),
    (3723, 5, 48),
    (4048, 5, 30),
    (2172, 6, 35),
    (3074, 6, 11),
    (3882, 6, 17),
    (1364, 7, 44),
    (2147, 7, 46),
    (819, 9, 49),
    (1825, 9, 10),
    (3585, 9, 35),
    (538, 10, 29),
    (82, 11, 35),
    (458, 11, 12),
    (1984, 11, 15),
    (4008, 12, 1),
    (661, 13, 12),
    (2898, 13, 30),
    (1541, 14, 27),
    (2778, 14, 34),
    (3224, 15, 31),
    (539, 16, 27),
    (960, 19, 27),
    (2488, 22, 58),
    (1003, 24, 38),
    (3466, 24, 41),
    (3314, 25, 46),
    (3353, 28, 48),
    (2187, 31, 54),
    (3728, 31, 37),
    (732, 33, 1),
    (3312, 36, 9),
    (3266, 52, 1),
    (691, 53, 46),
    (2297, 55, 35),
    (1969, 57, 24),
    (3068, 58, 38),
    (1969, 63, 40),
)


def scene(wall, robot, face, cells, headings, moves):
    anchor = robot
    for action in moves:
        nxt = w.NEXT[anchor, action]
        if nxt != w.PAD and not wall.flat[nxt]:
            anchor = nxt
    dist = distance(wall, anchor)
    dist[wall.ravel().astype(bool)] = -1
    dist[robot] = -1
    return [
        np.flatnonzero(wall).tolist(),
        int(robot),
        int(face),
        int(dist.argmax()),
        np.stack((cells, headings), axis=1).tolist(),
        moves.tolist(),
    ]


def empty_views(test):
    def rng(i):
        return stream(DEFAULT_SEED, 2, i)

    walls = test["wall"][test["map_id"]]
    blocked = w.wall_table(walls)
    bot = test["robot"][:, 0]
    one = free_cells(blocked, rng(2), bot)
    blocked[np.arange(len(bot)), one] = True
    two = free_cells(blocked, rng(5), bot)
    directions = np.stack(
        [rng(i).integers(4, size=len(bot), dtype=np.uint8) for i in (3, 6)], axis=1
    )
    return [
        [
            i,
            probe,
            scene(
                walls[i],
                bot[i],
                test["facing"][i, 0],
                (one[i], two[i]),
                directions[i],
                test["actions"][i, :t],
            ),
        ]
        for i, t, probe in EMPTY_PROBES
    ]


def memory_pairs(seen):
    """Two histories per map. Only t=0 differs. One returns after gap misses.

    Opposite ends of a five-cell corridor are seen at t=1. One target
    reflects along this corridor, the other travels perpendicular to it.
    Short and long designs use different perpendicular path periods.
    """
    rng = stream(DEFAULT_SEED, 3, 0)
    count = 128
    pairs = []
    board = np.arange(64).reshape(8, 8)
    for gap in (5, 9, 17, 41):
        for j in range(count):
            demo = gap == 5 and j == 0
            for trial in range(4096):
                x = 0 if demo else int(rng.integers(4))
                y = 4 if gap == 5 else 3
                sym = j % 8

                def rotate(a, sym=sym):
                    return np.rot90(a[:, ::-1] if sym >= 4 else a, sym % 4).copy()

                blocked = np.zeros_like(board, dtype=np.uint8)
                if x:
                    blocked[y, x - 1] = 1
                if x + 5 < 8:
                    blocked[y, x + 5] = 1
                blocked[y + 2, [x, x + 4]] = 1
                allowed = blocked == 0
                allowed[: y + 2, [x, x + 4]] = False
                allowed[y, x : x + 5] = False
                allowed[y + 2 :, x + 2] = False
                if not demo or trial:
                    extra = rng.choice(
                        np.flatnonzero(allowed), int(rng.integers(2, 8)), replace=False
                    )
                    blocked.ravel()[extra] = 1
                wall = rotate(blocked)
                key = w.canonical(wall)
                if key not in seen and connected(wall):
                    seen.add(key)
                    break
            else:
                raise RuntimeError("No disjoint challenge map")
            pair = [gap]
            loc = rotate(board).ravel().argsort()
            origin = y * 8 + x
            direction = np.array(
                [
                    np.flatnonzero(w.NEXT[loc[origin + 2]] == loc[n]).item()
                    for n in w.NEXT[origin + 2, :4]
                ]
                + [w.WAIT],
                dtype=np.uint8,
            )
            tape = np.full(ds.FRAMES - 1, w.WAIT, np.uint8)
            tape[1] = w.DOWN
            if gap > 5:
                tape[2] = w.DOWN
                tape[gap] = w.UP
            tape[gap + 1] = w.UP
            # Future robot commands are independent of which history occurred.
            tape[gap + 3 :] = rng.integers(5, size=len(tape[gap + 3 :]), dtype=np.uint8)
            variants = ([1, 12], [w.LEFT, w.UP]), ([8, 3], [w.UP, w.RIGHT])
            for variant in [0, 1] if demo else rng.permutation(2):
                c, h = variants[variant]
                order = rng.permutation(2)
                starts = loc[origin + np.asarray(c)][order]
                headings = direction[h][order]
                pair.append(
                    scene(
                        wall,
                        loc[origin + 18],
                        direction[w.UP],
                        starts,
                        headings,
                        direction[tape[: gap + 2]],
                    )
                )
            pairs.append(pair)
    return pairs
