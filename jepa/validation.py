"""Proper scores for variable area. All labels and Bayes probabilities are scoring only."""

from __future__ import annotations

import numpy as np
import torch

from . import data as ds
from . import world as w
from .bayes import reference
from .selection import validation_blocks


@torch.inference_mode()
def predict(model, pub, rows, times, device, bf16, chunk):
    """No future camera input to any root. Share the real chronological prefix."""
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        end = times[-1] + 1
        images = torch.as_tensor(ds.frames(pub, rows, 0, end), device=device)
        actions = torch.as_tensor(
            pub["actions"][rows, : end + 9], device=device, dtype=torch.long
        )
        ids = torch.as_tensor(times, device=device)
        states = model.online.sequence(images, actions[:, : end - 1])
        z = states.index_select(1, ids).flatten(0, 1)
        plans = actions.unfold(1, 10, 1).index_select(1, ids).flatten(0, 1)
        del states
        result = []
        for i in range(0, len(z), chunk):
            pred = model.imagine(z[i : i + chunk], plans[i : i + chunk]).probabilities()
            pred["robot"] = pred["robot"].argmax(-1)
            pred["static"] = pred["static"] >= 0.5
            for name in ("heading", "motion"):
                pred[name] = pred[name].argmax(-1).flatten(2)
            result.append({k: v.cpu().numpy() for k, v in pred.items()})
        return {k: np.concatenate([r[k] for r in result]) for k in result[0]}


def collect(pub, gt, rows, times, pred, eq):
    n = len(rows) * len(times)
    times = np.asarray(times)
    ids = np.repeat(rows, len(times))
    t = np.tile(times, len(rows))
    ix = (ids[:, None], t[:, None] + np.arange(11))
    loc = w.footprint(gt["anchor"][ix], gt["shape"][ids, None, :])
    occ = np.zeros((n, 11, 65), np.uint8)
    np.put_along_axis(occ, loc, 1, axis=-1)
    y = occ[:, :, :64]
    p = pred["occupancy"].reshape(n, 11, 64)
    b = eq["occupancy"].reshape(n, 11, 64)
    if np.any(b[y.astype(bool)] <= 0):
        raise ArithmeticError("Reference assigns zero support to truth")
    metrics = {
        "brier": ((p - y) ** 2).sum(-1),
        "oracle": ((b - y) ** 2).sum(-1),
        "distance": ((p - b) ** 2).sum(-1),
        "mass": p.sum(-1),
        "oracle_mass": b.sum(-1),
        "mass_mae": abs(p.sum(-1) - y.sum(-1)),
        "threshold_set_acc": ((p >= 0.5) == y).all(-1),
        "robot": pred["robot"] == pub["robot"][ix],
        "static": (pred["static"] == pub["wall"][pub["map_id"][ids], None]).mean((-2, -1)),
    }
    shape = gt["shape"][ids]
    count = (shape != 0).sum(-1)
    area = (loc[:, 0, :] < 64).sum(-1)
    for key in ("heading", "motion"):
        true = np.repeat(gt[key][ix], 2, axis=-1)
        valid = (loc < 64) & (true != w.NA)
        hit = (np.take_along_axis(pred[key], np.minimum(loc, 63), axis=-1) == true) & valid
        metrics[key + "_hits"] = hit.sum(-1)
        metrics[key + "_cells"] = valid.sum(-1)
    for name, labels in (("count", count), ("area", area)):
        q = pred[name].astype(float)
        target = np.eye(q.shape[-1])[labels - 1][:, None, :]
        post = eq[name].reshape(n, 1, -1).astype(float)
        for kind, prob in [("", q), ("oracle_", post)]:
            metrics[kind + name + "_acc"] = prob.argmax(-1) == (labels[:, None] - 1)
            metrics[kind + name + "_nll"] = -np.log(np.maximum((prob * target).sum(-1), 1e-30))
            metrics[kind + name + "_brier"] = np.square(prob - target).sum(-1)
        metrics[name + "_distance"] = np.square(q - post).sum(-1)
        metrics[name + "_predicted_mean"] = q @ np.arange(1, q.shape[-1] + 1)
    metrics["mass_head_gap"] = abs(metrics["area_predicted_mean"] - metrics["mass"])
    obs = pub["observed"][rows]
    seen = (obs < 64).sum(-1)
    visible = seen[:, times].ravel()
    past = seen.cumsum(1)[:, times].ravel()
    gap = ds.empty_streak(obs)[:, times].ravel()
    bodies = loc[:, 0].reshape(n, 2, 2)
    fov = w.FOV[pub["facing"][ids, t], pub["robot"][ids, t]]
    vis = (
        (bodies != 64) & np.take_along_axis(fov[:, None, :], np.minimum(bodies, 63), axis=-1)
    ).sum(-1)
    partial = ((shape >= 2) & (vis == 1)).any(1)
    pose = pub["robot"][ids, t]
    prev = np.maximum(t - 1, 0)
    turn = (pub["facing"][ids, t] != pub["facing"][ids, prev]) & (
        pose == pub["robot"][ids, prev]
    )
    masks = {
        "all": np.ones(n, bool),
        "never_seen": past == 0,
        "blank5_after_sighting": (gap >= 5) & (past > 0),
        "visible_none": visible == 0,
        "all_cells_visible": visible == area,
        "hidden_count": (count == 2) & ((vis > 0).sum(1) == 1),
        "partial_body": partial,
        "future_conflict": gt["conflict"][ix][:, 1:].any(-1),
        "blocked_turn_blank": turn & (visible == 0),
        "count_ambiguous": eq["count"].reshape(n, 2).max(-1) < 0.99,
        "count_resolved": eq["count"].reshape(n, 2).max(-1) > 0.999999,
    }
    for c, a in ((1, 1), (1, 2), (2, 2), (2, 3), (2, 4)):
        masks[f"n{c}_a{a}"] = (count == c) & (area == a)
    if any(not np.isfinite(z).all() for z in metrics.values()):
        raise FloatingPointError("Non-finite validation score")
    return {
        name: dict(
            roots=int(mask.sum()),
            **{
                key: np.broadcast_to(value, (n, 11))[mask].sum(0, dtype=float)
                for key, value in metrics.items()
            },
        )
        for name, mask in masks.items()
        if mask.any()
    }


def summarize(stats):
    out = {}
    for name, group in stats.items():
        num = group.pop("roots")
        for key in ("heading", "motion"):
            hits = group.pop(key + "_hits")
            cells = group.pop(key + "_cells")
            group[key + "_acc"] = [float(x / y) if y else None for x, y in zip(hits, cells)]
        result = {k: v if isinstance(v, list) else (v / num).tolist() for k, v in group.items()}
        result["roots"] = num
        result["mean_future"] = float(np.mean(result["brier"][1:]))
        result["oracle_mean_future"] = float(np.mean(result["oracle"][1:]))
        result["distance_future"] = float(np.mean(result["distance"][1:]))
        out[name] = result
    return {"score": out["all"]["mean_future"], "groups": out}


def evaluate(
    model, pub, truth, count, device, bf16, micro, *, cache=None, chunk=96, test_limit=None
):
    if min(micro, chunk) < 1:
        raise ValueError("Use positive validation sizes")
    training = model.training
    model.eval()
    stats = {}
    try:
        full = count is None
        if test_limit is not None and (not full or not 1 <= test_limit <= len(pub["robot"])):
            raise ValueError("Invalid test subset.")
        blocks = (
            [(np.arange(test_limit or len(pub["robot"])), tuple(range(64)))]
            if full
            else validation_blocks(pub, count)
        )
        for rows, times in blocks:
            lo = 0
            while lo < len(rows):
                ids = rows[lo : lo + micro]
                try:
                    pred = predict(model, pub, ids, times, device, bf16, chunk)
                except torch.cuda.OutOfMemoryError:
                    if device.type != "cuda" or micro == chunk == 1:
                        raise
                    micro, chunk = max(micro // 2, 1), max(chunk // 2, 1)
                    torch.cuda.empty_cache()
                    continue
                key = (id(pub), tuple(ids), times)
                if cache is not None and key in cache:
                    eq = cache[key]
                else:
                    eq = reference(pub, ids, times)
                    if cache is not None:
                        cache[key] = eq
                groups = collect(pub, truth, ids, times, pred, eq)
                for name, g in groups.items():
                    total = stats.setdefault(name, {})
                    for field, v in g.items():
                        total[field] = total.get(field, 0) + v
                lo += len(ids)
                if full and (lo % 128 < len(ids) or lo == len(rows)):
                    print(f"test | {lo}/{len(rows)} episodes", flush=True)
        return summarize(stats)
    finally:
        model.train(training)


def show_validation(step, results, best):
    g = results["groups"]["all"]
    print(
        f"VAL {step} | {g['roots']} roots | mean H1-10 {results['score']:.6f} | Bayes {g['oracle_mean_future']:.6f} | "
        f"H0 count {g['count_acc'][0]:.2%}/{g['oracle_count_acc'][0]:.2%} area {g['area_acc'][0]:.2%}/{g['oracle_area_acc'][0]:.2%} (model/Bayes) | "
        f"mass {g['mass'][0]:.3f} | best {best}",
        flush=True,
    )
