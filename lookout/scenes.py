"""The simulator alone reads initial object labels. All input history is reproduced causally."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from jepa import data as ds
from jepa.profiles import FULL, check_profile

from .mpc import Controls
from .world import Scene, distance, number

OUT = ds.ROOT / "runs" / "gui"
FORMAT = "phase2b2d_plus.front_mpc.session.v2"
OLD_FORMAT = "phase2b2d.front_mpc.session.v1"
PROFILE = FULL
DATA = FULL.data


def configure(profile, folder=None):
    """Bind the single desktop session to its selected local dataset."""
    global PROFILE, DATA
    PROFILE = profile
    DATA = folder or profile.data
    for fn in (pairs, record, demos, tags):
        fn.cache_clear()
    check_profile(DATA, PROFILE)


@lru_cache(maxsize=1)
def demos():
    path = DATA / "demos.json"
    if ds.digest(path) != ds.manifest(DATA)["demos_sha256"]:
        raise ValueError(f"Invalid demo catalog at {path}.")
    return json.loads(path.read_text(encoding="utf-8"))


TASK_NAMES = ("Hidden count", "Partial body", "One vs two", "Asymmetric wall")
NOTES = (
    "An earlier glimpse can reveal a second body.",
    "Does the visible cell have a hidden partner?",
    "Rigid bar or two singles? Inspect the split at H2.",
    "One lane is blocked. Which cells reverse at H1?",
)
TRAIN_NAMES = ("Two singles", "Rigid bar", "Body conflict")
SHOW_HINTS = (
    "An obstacle just left view. Compare Explore 0 and 30, then step.",
    "Compare Explore 0 and 30 at the same starting frame.",
    "Compare Up into a wall with Wait. Only the camera turns.",
    "Compare vertex and swap risk along a narrow corridor.",
    "Compare conservative and exploratory routes around the divider.",
    "Both obstacles try the same cell. Step to see the reflection.",
    "The two moving bodies try to exchange cells on the first tick.",
)


def unpack(s, legacy=False):
    v = dict(s)
    if legacy:
        v["objects"] = [(*o, 1) for o in v["objects"]]
        v["cut"] = int(v.get("pair", "").startswith("memory/"))
    v.update(
        walls=tuple(v["walls"]),
        objects=tuple(tuple(o) for o in v["objects"]),
        prefix=tuple(v["prefix"]),
    )
    return Scene(**v).validate()


# These seven hand-authored showcase scenes are independent of the data splits.
SHOWCASES = (
    Scene("Reacquire a track", (42, 51, 52, 59, 60), 27, 2, 6, ((9, 3, 1), (55, 1, 1)), (1,)),
    Scene(
        "Look before crossing",
        (0, 1, 2, 9, 10, 13, 21, 23, 31),
        4,
        0,
        47,
        ((41, 1, 1), (44, 1, 1)),
        (),
    ),
    Scene(
        "Turn or wait",
        (12, 13, 22, 23, 31, 35, 39, 43, 44, 51, 59),
        52,
        0,
        4,
        ((15, 2, 1), (37, 3, 1)),
        (2,),
    ),
    Scene(
        "Head-on approach",
        (16, 17, 18, 20, 21, 22, 32, 33, 34, 36, 37, 38),
        25,
        3,
        30,
        ((27, 2, 1), (46, 0, 1)),
        (),
    ),
    Scene(
        "Two paths",
        (11, 19, 27, 35, 43, 44, 45, 6, 14),
        25,
        3,
        30,
        ((10, 1, 1), (49, 3, 1)),
        (),
    ),
    Scene("Shared destination", (8, 9, 10, 38, 46, 54), 44, 0, 3, ((27, 3, 1), (29, 2, 1)), ()),
    Scene(
        "Edge exchange", (2, 3, 4, 5, 40, 41, 47, 55), 35, 0, 7, ((27, 3, 1), (28, 2, 1)), ()
    ),
)

FEATURES = tuple(
    (scene.name, scene.validate(), note)
    for scene, note in zip(SHOWCASES, SHOW_HINTS, strict=True)
)


@dataclass(frozen=True)
class Request:
    scene: Scene
    moves: tuple[int, ...]
    ctrl: Controls
    forget: bool = False
    since: int = 0

    @property
    def scripted(self):
        return self.scene.prefix[: len(self.moves)] == self.moves and len(self.moves) < len(
            self.scene.prefix
        )

    @property
    def anchored(self):
        return bool(self.scene.prefix) and self.moves == self.scene.prefix

    @property
    def start(self):
        # Replay the early frames normally and reset exactly when the common suffix starts.
        return (
            self.scene.cut if self.forget and len(self.moves) >= self.scene.cut else self.since
        )

    @property
    def frames(self):
        return len(self.moves) + 1 - self.start

    def validate(self):
        self.ctrl.validate()
        self.scene.validate()
        if len(self.moves) > 2048 or not all(number(v, 5) for v in self.moves):
            raise ValueError("Invalid move history.")
        if type(self.forget) is not bool or (
            self.forget and (not self.scene.cut or self.since)
        ):
            raise ValueError("Invalid suffix.")
        if not number(self.since, len(self.moves) + 1):
            raise ValueError("Invalid memory start.")
        check_id(self.scene)
        return self


def open_scene(scene, ctrl):
    return Request(scene, scene.prefix, ctrl).validate()


def check_id(s):
    if s.pair:
        kind, i, side = s.pair.split("/")
        limit = {
            "memory": len(demos()["memory"]),
            "empty": len(demos()["empty"]),
            "pair": 512,
            "train": PROFILE.episodes,
        }.get(kind, 0)
        if not i.isdecimal() or int(i) >= limit or side not in ("0", "1"):
            raise ValueError("Invalid matched scene ID.")


def legacy(row, name, pair, probe=None, cut=0, wait=False):
    walls, r, face, goal, objects, moves = row
    if wait:
        moves = moves[:-1] + [4]
    return Scene(
        name,
        tuple(walls),
        r,
        face,
        goal,
        tuple((*o, 1) for o in objects),
        tuple(moves),
        pair,
        probe,
        cut,
    ).validate()


def memory(index, side=0):
    row = demos()["memory"][index]
    return legacy(
        row[1 + side],
        f"Gap {row[0]}  /  {index + 1:03d}  /  {'AB'[side]}",
        f"memory/{index}/{side}",
        cut=1,
    )


def empty(index, side=0):
    i, probe, row = demos()["empty"][index]
    return legacy(
        row,
        f"Test {i}  /  {'Turn' if side else 'Wait'}",
        f"empty/{index}/{side}",
        probe,
        wait=not side,
    )


@lru_cache(maxsize=1)
def pairs():
    return ds.memory_index(DATA)


@lru_cache(maxsize=1)
def tags():
    return ds.provenance(DATA)


@lru_cache(maxsize=2)
def record(split):
    pub = ds.inputs(split, DATA)
    gt = ds.labels(split, DATA)
    return pub, gt["anchor"][:, 0].copy(), gt["heading"][:, 0].copy(), gt["shape"]


def recorded(split, row, t, name, pair="", probe=None, cut=0):
    pub, c, h, k = record(split)
    wall = pub["wall"][pub["map_id"][row]]
    robot, anchor = map(int, pub["robot"][row, [0, t]])
    face = int(pub["facing"][row, 0])
    moves = tuple(map(int, pub["actions"][row, :t]))
    # Public goal synthesis is identical on the two sides and independent of hidden bodies.
    dist = distance(wall, anchor)
    dist[wall.ravel().astype(bool)] = -1
    dist[robot] = -1
    objects = tuple((int(p), int(a), int(b)) for p, a, b in zip(c[row], h[row], k[row]) if b)
    return Scene(
        name,
        tuple(map(int, np.flatnonzero(wall))),
        robot,
        face,
        int(dist.argmax()),
        objects,
        moves,
        pair,
        probe,
        cut,
    ).validate()


def challenge(i, side=0):
    m = pairs()
    task = int(m["task"][i])
    row = int(m["rows"][i, side])
    name = f"{TASK_NAMES[task]}   #{i:03d}   /   {'AB'[side]}"
    return recorded(
        ds.CHALLENGE,
        row,
        int(m["anchor"][i]),
        name,
        f"pair/{i}/{side}",
        int(m["probe"][i]),
        int(m["start"][i]),
    )


def training(row):
    z = tags()
    kind = int(z["kind"][row])
    if not kind:
        raise ValueError("Choose an augmented training row.")
    paired = int(z["mate"][row]) >= 0
    return recorded(
        "train",
        row,
        int(z["event"][row]),
        f"{TRAIN_NAMES[kind - 1]}   /   {row}",
        f"train/{row}/{int(kind == 1)}" if paired else "",
        cut=int(z["event"][row]) - 2 if paired else 0,
    )


def other(s):
    kind, i, side = s.pair.split("/")
    if kind == "train":
        mate = int(tags()["mate"][int(i)])
        if mate < 0:
            raise ValueError("No matched training scene for this row.")
        return training(mate)
    return {"memory": memory, "empty": empty, "pair": challenge}[kind](int(i), 1 - int(side))


def save(q, name, folder=None):
    name = name.strip()
    if not name or len(name) > 50 or any(ord(ch) < 32 for ch in name):
        raise ValueError("Enter a name of 1 to 50 characters.")
    q = replace(q, scene=replace(q.scene, name=name)).validate()
    folder = folder or OUT / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    with file.open("x", encoding="utf-8") as f:
        json.dump(
            dict(format=FORMAT, scale=PROFILE.name, **asdict(q)),
            f,
            indent=2,
            ensure_ascii=False,
        )
    return file


def load(file):
    file = Path(file)
    if file.stat().st_size > 128 * 1024:
        raise ValueError("Scene file exceeds 128 KiB.")
    obj = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("format") not in (FORMAT, OLD_FORMAT):
        raise ValueError("Choose a compatible MPC scene JSON.")
    scene = unpack(obj["scene"], obj["format"] == OLD_FORMAT)
    # Saved layouts are portable. A training ID is private to its data scale.
    if scene.pair.startswith("train/") and obj.get("scale", "current") != PROFILE.name:
        scene = replace(scene, pair="")
    return Request(
        scene, tuple(obj["moves"]), Controls(**obj["ctrl"]), obj["forget"], obj.get("since", 0)
    ).validate()


def copy_live(q, state):
    # Editing never inherits recorded prefixes, challenge markers or a warm belief.
    return Scene(
        q.scene.name, q.scene.walls, state.robot, state.face, q.scene.goal, state.objects
    )
