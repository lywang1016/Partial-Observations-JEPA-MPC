"""Exact public-history filter for the ordinary generator. No label arguments.

Each surviving initial hypothesis retains its prior weight after a transition.
Each new observation is used only at the corresponding anchor and later.
"""

from __future__ import annotations

import numpy as np

from . import world as w

BITS = np.concatenate(
    [np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64)), np.zeros(1, np.uint64)]
)
VIEWS = (w.FOV.astype(np.uint64) * BITS[:64]).sum(-1)
PRIOR = np.array(w.SHAPE_PRIOR)
# Single and unordered two-body shape priors.
GROUP = np.zeros(16)
for a in (1, 2, 3):
    GROUP[a] = 0.5 * PRIOR[a]
    for b in range(a, 4):
        GROUP[a * 4 + b] = 0.5 * PRIOR[a] * PRIOR[b] * (1 if a == b else 2)


class Kernel:
    """Compact state space for one map. Implement conflicts independently via bitmaps."""

    def __init__(self, wall):
        block = w.wall_table(wall[None])[0]
        places = [(0, 64)]
        for k in range(1, 4):
            places.extend(
                (k, p)
                for p in range(64)
                if not block[p] and (k == 1 or not block[w.TAIL[k, p]])
            )
        sh, anchor = np.array(places).T
        n = len(places) * 4
        self.n = n
        index = np.full((4, 65), -1, int)
        index[sh, anchor] = np.arange(len(places))
        pose = np.arange(n)
        hd = pose % 4
        a = anchor[pose // 4]
        s = sh[pose // 4]
        tail = w.TAIL[s, a]
        target = index[s, w.NEXT[a, hd]]
        after = hd ^ (target < 0)
        other = index[s, w.NEXT[a, after]]
        next_pose = np.where(other < 0, pose // 4, other) * 4 + after
        reverse = (pose // 4) * 4 + (after ^ 1)
        bits = BITS[a] | BITS[tail]
        forward = bits[next_pose]
        meet = (forward[:, None] & forward[None, :]) != 0
        moving = forward != bits
        exchange = (
            ((after[:, None] ^ after[None, :]) == 1)
            & moving[:, None]
            & moving[None, :]
            & ((forward[:, None] & bits[None, :]) != 0)
        )
        self.jump = (
            np.where(
                meet | exchange,
                reverse[:, None] * n + reverse,
                next_pose[:, None] * n + next_pose,
            )
            .astype(np.int32)
            .ravel()
        )
        # Only one of four equivalent null headings is ever initialized.
        ok = (pose[:, None] // 4 < pose[None, :] // 4) & ((bits[:, None] & bits[None, :]) == 0)
        ok[1:4, :] = False
        self.initial = np.flatnonzero(ok.ravel()).astype(np.int32)
        self.bits = (bits[:, None] | bits[None, :]).ravel()
        self.group = (s[:, None] * 4 + s[None, :]).astype(np.uint8).ravel()
        self.a = a
        self.tail = tail
        self.s = s
        self.group_area = sized(np.arange(16) // 4) + sized(np.arange(16) % 4)
        self.group_count = 1 + (np.arange(16) >= 4).astype(int)
        self.n2 = self.group_count == 2

    def start(self, robot):
        z = self.initial[(self.bits[self.initial] & BITS[robot]) == 0]
        counts = np.bincount(self.group[z], minlength=16)
        if (counts[GROUP > 0] == 0).any():
            raise ValueError("The layout cannot realize the full shape prior.")
        return z, GROUP / np.maximum(counts, 1)

    def row(self, origin, face, observed, times):
        z, unit = self.start(origin[0])
        obs = BITS[observed].sum(-1)
        visibility = VIEWS[face, origin]
        keep = set(times)
        occ = np.empty((len(times), 11, 64), np.float32)
        count = np.empty((len(times), 2), np.float32)
        area = np.empty((len(times), 4), np.float32)
        j = 0
        for t in range(int(times[-1]) + 1):
            if t:
                z = self.jump[z]
            z = z[(self.bits[z] & visibility[t]) == obs[t]]
            if not len(z):
                raise ValueError(f"Impossible observation at t={t}")
            if t not in keep:
                continue
            groups = self.group[z]
            pr = np.bincount(groups, minlength=16) * unit
            norm = pr.sum()
            pr /= norm
            count[j] = [pr[~self.n2].sum(), pr[self.n2].sum()]
            area[j] = np.bincount(self.group_area, pr, minlength=5)[1:5]
            weights = unit[groups] / norm
            future = z
            for h in range(11):
                if h:
                    future = self.jump[future]
                # Preserve multiplicity when two initial trajectories merge.
                by_pose = np.bincount(
                    future // self.n, weights, minlength=self.n
                ) + np.bincount(future % self.n, weights, minlength=self.n)
                occ[j, h] = (
                    np.bincount(self.a, by_pose, minlength=65)
                    + np.bincount(self.tail, by_pose, minlength=65)
                )[:64]
            j += 1
        return occ, count, area


def sized(shapes):
    return (shapes > 0).astype(int) + (shapes >= 2).astype(int)


def reference(pub, rows, times):
    rows = np.asarray(rows)
    if not len(times) or not np.all(np.diff(times) > 0) or min(times) < 0 or max(times) >= 64:
        raise ValueError("Need increasing anchor times in [0, 63]")
    ans = [None] * len(rows)
    ids = pub["map_id"][rows]
    for i in np.unique(ids):
        kernel = Kernel(pub["wall"][i])
        for j in np.flatnonzero(ids == i):
            r = rows[j]
            ans[j] = kernel.row(pub["robot"][r], pub["facing"][r], pub["observed"][r], times)
    return {k: np.stack(v) for k, v in zip(("occupancy", "count", "area"), zip(*ans))}
