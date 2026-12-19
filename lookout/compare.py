"""Paired diagnostics at the recorded anchor. Independent of the online MPC session."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from jepa import data as ds

from .scenes import challenge, pairs, record
from .world import State, occupied


@dataclass
class Comparison:
    index: int
    task: int
    start: int
    anchor: int
    probe: int
    plan: np.ndarray
    scenes: list
    truth: list
    views: list
    scores: np.ndarray
    errors: np.ndarray
    image: np.ndarray


def compare(engine, index):
    meta = pairs()
    task, t, start, probe = (int(meta[k][index]) for k in ("task", "anchor", "start", "probe"))
    pub = record(ds.CHALLENGE)[0]
    sample = ds.prefix(pub, meta["rows"][index], t)
    images = sample["images"]
    hist = sample["history_actions"]
    plans = sample["plan"]
    if not (
        np.array_equal(images[0, start:], images[1, start:])
        and np.array_equal(hist[0, start:], hist[1, start:])
        and np.array_equal(plans[0], plans[1])
    ):
        raise ValueError("This pair does not have a common suffix and plan.")
    scenes = [challenge(index, i) for i in (0, 1)]
    truth = []
    streams = []
    for side, scene in enumerate(scenes):
        wall = scene.grid()
        state = State.start(scene)
        frames = [state.sense(wall)]
        for a in scene.prefix:
            state = state.advance(wall, a)
            frames.append(state.sense(wall))
        if not np.array_equal(np.stack([x.image for x in frames]), images[side]):
            raise ValueError("Replayed images differ from the paired evaluation.")
        streams.append(frames)
        path = [state]
        for a in plans[side]:
            path.append(path[-1].advance(wall, int(a)))
        truth.append(path)
    # Like evaluate.py, compute the common-suffix forecast once. Both sides share it.
    if hasattr(engine, "paired"):
        full = engine.paired(images, hist, plans)
        short = engine.paired(images[:1, start:], hist[:1, start:], plans[:1])
        predictions = [{k: v[i] for k, v in full.items()} for i in (0, 1)]
        predictions.append({k: v[0] for k, v in short.items()})
    else:
        predictions = []
        for side, begin in ((0, 0), (1, 0), (0, start)):
            fs = streams[side][begin:]
            z = engine.assimilate(None, hist[side, begin:], fs)
            out = engine.imagine(z, fs[-1], plans[side : side + 1])
            predictions.append({k: v[0] for k, v in out.items()})
    scores = np.zeros((2, 2))
    errors = np.zeros((2, 2, 11))
    views = []
    for i in (0, 1):
        poses = np.array([st.robot + 64 * st.face for st in truth[i]])
        occ = np.zeros((11, 64))
        for h, st in enumerate(truth[i]):
            occ[h, list(occupied(st.objects))] = 1
        row = []
        for j, p in enumerate((predictions[i], predictions[2])):
            scores[i, j] = (
                p["count"][0, 1] if task in (0, 2) else p["occupancy"][int(task == 3), probe]
            )
            errors[i, j] = np.square(occ - p["occupancy"]).sum(-1)
            row.append(
                SimpleNamespace(
                    forecast=p, poses=poses, prior=None if j == 1 and t == start else True
                )
            )
        views.append(row)
    return Comparison(
        index,
        task,
        start,
        t,
        probe,
        plans[0],
        scenes,
        truth,
        views,
        scores,
        errors,
        images[0, -1],
    )


def event_label(task, probe):
    if task in (0, 2):
        return "H0   /   P(two bodies)"
    return f"H{int(task == 3)}   /   P(cell {probe} occupied)"
