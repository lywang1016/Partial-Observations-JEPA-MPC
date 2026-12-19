import numpy as np


def validation_blocks(pub, count):
    """Fixed, map-diverse subset. Rotate all eight offsets when count permits."""
    n = min(count, len(pub["robot"]))
    rng = np.random.default_rng(27491)
    # Shuffle within each map and visit all maps before taking their next rollout.
    ids = np.arange(len(pub["robot"])).reshape(-1, 8)
    ids = rng.permuted(ids, axis=1)
    rows = ids[rng.permutation(len(ids))].T.reshape(-1)[:n]
    for offset, part in enumerate(np.array_split(rows, 8 if n >= 8 else 1)):
        times = tuple(range(offset if n >= 8 else 3, 64, 8))
        yield part, times
