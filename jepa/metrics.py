"""Present the existing horizon-wise validation accumulators without another model pass."""

from statistics import fmean

HEADS = (
    ("Robot position", "top-1", "robot"),
    ("Static map", "per cell", "static"),
    ("Dynamic occupancy", "exact map", "threshold_set_acc"),
    ("Heading", "true cells", "heading_acc"),
    ("Actual motion", "true cells", "motion_acc"),
    ("Body count", "top-1", "count_acc"),
    ("Occupied area", "top-1", "area_acc"),
)


def forecasts(series):
    """H0 is the filtered current belief, excluded from forecast means."""
    future = [x for x in series[1:] if x is not None]
    return {
        **{f"H{h}": v for h, v in enumerate(series)},
        "mean_H1_H10": fmean(future) if future else None,
    }


def decoder_rows(split, group):
    return [
        dict(split=split, head=name, unit=unit, **forecasts(group[key]))
        for name, unit, key in HEADS
    ]


def print_metrics(split, group):
    columns = ["H0", "H1", "H5", "H10", "mean_H1_H10"]

    def show(name, unit, values, fmt):
        fields = ["n/a" if values[col] is None else format(values[col], fmt) for col in columns]
        print(f"{name:<19} {unit:<11}" + "".join(f"{s:>11}" for s in fields))

    print(f"\n{split.upper()} | {group['roots']:,} forecast origins | decoder accuracy")
    print(
        f"{'Head':<19} {'Scoring':<11}"
        + "".join(f"{c:>11}" for c in columns[:-1])
        + f"{'Avg H1-10':>11}"
    )
    for row in decoder_rows(split, group):
        show(row["head"], row["unit"], row, ".2%")
    print(
        "Dynamic requires all 64 cells correct at p >= 0.5. Heading and motion use valid occupied cells."
    )
    for name, unit, key in (
        ("Occupancy Brier", "sum/grid", "brier"),
        ("Bayes Brier", "sum/grid", "oracle"),
        ("JEPA vs Bayes", "squared L2", "distance"),
        ("Occupancy mass", "cells", "mass"),
        ("Mass MAE", "cells", "mass_mae"),
    ):
        show(name, unit, forecasts(group[key]), ".5f")
    print(flush=True)
