"""Independent checks on matched histories and targeted simulation events."""

import numpy as np

from . import data as ds
from . import world as w


def require(cond, why):
    if not cond:
        raise AssertionError(why)


def check_pairs(pub, gt, index):
    r = index["rows"]
    require(np.array_equal(np.sort(r.ravel()), np.arange(len(pub["robot"]))), "Pair partition")
    results = {}
    for k, name in enumerate(ds.TASKS):
        ix = np.flatnonzero(index["task"] == k)
        require(len(ix) > 0, "Missing task")
        a, b = r[ix].T
        t = int(index["anchor"][ix[0]])
        start = int(index["start"][ix[0]])
        require(
            (index["anchor"][ix] == t).all()
            and (index["start"][ix] == start).all()
            and 0 < start <= t,
            "Bad prefix length",
        )
        for key in ("map_id", "robot", "facing", "actions"):
            require(np.array_equal(pub[key][a], pub[key][b]), f"Unmatched {key}")
        x = ds.frames(pub, a, 0, t + 1)
        z = ds.frames(pub, b, 0, t + 1)
        require(np.array_equal(x[:, start:], z[:, start:]), "Different control inputs")
        require(
            np.any(x[:, :start] != z[:, :start], axis=(1, 2, 3, 4)).all(),
            "No identifying history",
        )
        y1, y2 = [ds.targets(pub, gt, rows, t) for rows in (a, b)]
        pa, pb = [y["occupancy"].reshape(len(ix), 11, 64) for y in (y1, y2)]
        probe = index["probe"][ix]
        pick = np.arange(len(ix))
        if k == 0:
            require(
                (y1["count"] == 0).all()
                and (y2["count"] == 1).all()
                and (pub["observed"][a, t] == 64).all(),
                "Count contrast",
            )
            require(
                (pa[pick, 0, probe] == 0).all() and (pb[pick, 0, probe] == 1).all(),
                "Hidden body probe",
            )
        if k == 1:
            require(
                (y1["area"] == 1).all()
                and (y2["area"] == 0).all()
                and (pub["observed"][a, t, 0] < 64).all()
                and (pub["observed"][a, t, 1] == 64).all(),
                "Partial view",
            )
            require(
                (pa[pick, 0, probe] == 1).all() and (pb[pick, 0, probe] == 0).all(),
                "Hidden tail probe",
            )
        if k >= 2:
            require(
                np.array_equal(pa[:, 0], pb[:, 0])
                and (y1["count"] == 0).all()
                and (y2["count"] == 1).all(),
                "Not equal-area, different-count cases",
            )
            require(
                np.array_equal(y1["motion"][:, 0], y2["motion"][:, 0])
                and np.array_equal(y1["heading"][:, 0], y2["heading"][:, 0]),
                "Mismatched instantaneous motion",
            )
            h = 2 if k == 2 else 1
            require(np.array_equal(pa[:, :h], pb[:, :h]), "Divergence too soon")
            require(
                (pa[pick, h, probe] == 0).all() and (pb[pick, h, probe] == 1).all(),
                "Wrong wall outcome",
            )
            require(
                (np.abs(pa[:, h].astype(int) - pb[:, h]).sum(-1) == 2).all(),
                "Expected one diverging cell",
            )
        results[name] = dict(
            pairs=len(ix), anchor=t, common_suffix=t - start + 1, identical_at_anchor=True
        )
    return results


def check_interactions(pub, gt, tags, quota):
    kind, t, cue, mate = (tags[k] for k in ("kind", "event", "cue", "mate"))
    require(tuple(np.bincount(kind)) == quota, "Wrong training mixture")
    a = np.flatnonzero(kind == 2)
    b = mate[a]
    require(((b >= 0) & (kind[b] == 1) & (mate[b] == a)).all(), "Pair ownership")
    require(((t[b] == t[a]) & (cue[b] == cue[a])).all(), "Wrong timing")
    for key in ("map_id", "robot", "facing", "actions"):
        require(np.array_equal(pub[key][a], pub[key][b]), "Unmatched camera " + key)
    obs = pub["observed"]
    r = np.flatnonzero((kind == 1) | (kind == 2))
    require(((cue[r] >= 0) & (cue[r] <= t[r] - 3) & (t[r] < 64)).all(), "Cue time")
    require((obs[r, cue[r], 1] < 64).all(), "Hidden cue")
    require((obs[a, cue[a]] != obs[b, cue[b]]).any(-1).all(), "No identifying evidence")
    early = obs[np.flatnonzero(kind == 1), cue[kind == 1], :2].astype(int)
    dist = abs(early[:, 0] // 8 - early[:, 1] // 8) + abs(early[:, 0] % 8 - early[:, 1] % 8)
    require((dist > 1).all(), "Earlier singletons must be separated")
    suffix = t[a, None] - [2, 1, 0]
    require(
        np.array_equal(obs[a[:, None], suffix], obs[b[:, None], suffix]), "Different suffix"
    )
    moments = t[r, None] + np.arange(-2, 2)
    cells = w.footprint(gt["anchor"][r[:, None], moments], gt["shape"][r, None])
    xy = cells[:, :, :2].astype(int)  # Preserve cell correspondence at the split.
    xy[kind[r] == 1, :, 1] = cells[kind[r] == 1, :, 2]
    require((xy < 64).all(), "Bad approach")
    m = np.diff(xy, axis=1)
    require((m[:, :2] == m[:, :1, :1]).all() and (m[:, 0, 0] != 0).all(), "No common velocity")
    require(((m[:, 2] == -m[:, 1]).sum(1) == kind[r]).all(), "Wrong bounce count")
    require(((m[:, 2] == m[:, 1]).sum(1) == 2 - kind[r]).all(), "Wrong continuing cell")

    def physical(ids):
        j = t[ids, None] + np.arange(-2, 2)
        return np.sort(w.footprint(gt["anchor"][ids[:, None], j], gt["shape"][ids, None]), -1)

    left, right = physical(a), physical(b)
    require(np.array_equal(left[:, :3], right[:, :3]), "Different pre-event occupancy")
    require((left[:, 3] != right[:, 3]).any(-1).all(), "No physical contrast")
    c = np.flatnonzero(kind == 3)
    require((gt["conflict"][c, t[c] + 1] != 0).all(), "Missing conflict")
    bodies = w.cells(gt["anchor"][c, :64], gt["shape"][c, None])
    vis = w.FOV[pub["facing"][c, :64], pub["robot"][c, :64]]
    visible = (bodies < 64) & np.take_along_axis(vis[:, :, None, :], np.minimum(bodies, 63), -1)
    require(
        (visible & (np.arange(64)[None, :, None, None] <= t[c, None, None, None]))
        .any((1, 3))
        .all(),
        "No evidence for a conflict participant",
    )
    return dict(
        pairs=len(a),
        maps=len(np.unique(pub["map_id"][a])),
        identical_last_three=len(a),
        earlier_visible_separation=len(b),
        conflicts=len(c),
        approach_directions=np.bincount(gt["heading"][a, t[a], 0]).tolist(),
    )


def audit(folder):
    """Replay every logged transition and recompute each public detection."""
    from .sampling import connected

    manifest = ds.manifest(folder)
    seen = set()
    report = {}
    for split in (*ds.SPLITS, ds.CHALLENGE):
        pub = ds.inputs(split, folder)
        gt = ds.labels(split, folder)
        walls = pub["wall"]
        shape = gt["shape"]
        n = len(shape)
        require(
            n == manifest["splits"][split]["episodes"]
            and len(walls) == manifest["splits"][split]["maps"],
            "Size mismatch",
        )
        require(
            np.array_equal(
                pub["map_id"],
                np.repeat(np.arange(len(walls)), 2 if split == ds.CHALLENGE else 8),
            ),
            "Map indexing",
        )
        require(
            np.all((shape[:, 0] >= 1) & (shape[:, 0] <= 3) & (shape[:, 1] <= 3)),
            "Invalid count or shape",
        )
        require(
            (gt["motion"][:, 0] == w.NA).all()
            and (pub["actions"] < 5).all()
            and (pub["facing"] < 4).all(),
            "Invalid initial fields",
        )
        require(
            np.array_equal(
                gt["anchor"] == 64, np.broadcast_to(shape[:, None, :] == 0, gt["anchor"].shape)
            ),
            "Pad artifacts",
        )
        require(
            np.array_equal(gt["heading"] == 255, gt["anchor"] == 64)
            and np.array_equal(gt["motion"][:, 1:] == 255, gt["anchor"][:, 1:] == 64),
            "Invalid labels",
        )
        for wall in walls:
            key = w.canonical(wall)
            require(key not in seen and connected(wall), "Repeated or disconnected layout")
            seen.add(key)
        for lo in range(0, n, 4096):
            rows = slice(lo, min(lo + 4096, n))
            b = w.wall_table(walls[pub["map_id"][rows]])
            s = shape[rows]
            pos = gt["anchor"][rows]
            bot = pub["robot"][rows]
            face = pub["facing"][rows]
            q = w.footprint(pos, s[:, None, :])
            require(not (bot[:, 0, None] == q[:, 0]).any(), "Initial robot overlap")
            require(not b[np.arange(len(bot)), bot[:, 0]].any(), "Robot in wall")
            ordered = np.sort(q, axis=-1)
            require(
                not (
                    (ordered[:, :, :-1] == ordered[:, :, 1:]) & (ordered[:, :, 1:] != 64)
                ).any(),
                "Body overlap",
            )
            require(
                np.array_equal(w.observe(bot, q, face), pub["observed"][rows]),
                "Hidden observation leaked",
            )
            require(
                ((q < 64).sum(-1) == ((s > 0).sum(1) + (s >= 2).sum(1))[:, None]).all(),
                "Area drift",
            )
            for t in range(ds.FRAMES):
                require(w.legal(b, pos[:, t], s).all(), "Footprint in wall")
                if t == 0:
                    continue
                step = w.step(
                    b,
                    bot[:, t - 1],
                    pos[:, t - 1],
                    s,
                    gt["heading"][rows, t - 1],
                    pub["actions"][rows, t - 1],
                    face[:, t - 1],
                )
                for field, x in step._asdict().items():
                    require(
                        np.array_equal(x, (pub if field in pub else gt)[field][rows, t]),
                        f"Bad {field} t={t}",
                    )
        count = (shape != 0).sum(-1)
        area = count + (shape >= 2).sum(-1)
        table = {
            f"n{c}_a{a}": int(((count == c) & (area == a)).sum())
            for c, a in ((1, 1), (1, 2), (2, 2), (2, 3), (2, 4))
        }
        if split != ds.CHALLENGE:
            require(all(table.values()), "Missing configuration")
        report[split] = dict(
            episodes=n,
            maps=len(walls),
            histogram=table,
            mean_area=float(area.mean()),
            conflicts=int(np.count_nonzero(gt["conflict"])),
            frames_with_one_visible_cell=int(((pub["observed"] < 64).sum(-1) == 1).sum()),
        )
        print(split, n, table, flush=True)
        if split == ds.CHALLENGE:
            report["pairs"] = check_pairs(pub, gt, ds.memory_index(folder))
        del pub, gt
    return report
