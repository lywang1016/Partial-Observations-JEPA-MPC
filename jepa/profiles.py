"""Data budgets and filesystem layout shared by all four entry points."""

from dataclasses import dataclass

from . import data as ds
from .augment import LABELS


@dataclass(frozen=True)
class Profile:
    name: str
    maps: int
    epochs: int
    # Natural, two singles, rigid bar, body conflict.
    counts: tuple[int, int, int, int]

    @property
    def data(self):
        return ds.ROOT / "data" / self.name

    @property
    def run(self):
        return ds.ROOT / "runs" / self.name

    @property
    def episodes(self):
        return self.maps * 8

    def block_counts(self, i):
        """Spread integer remainders evenly. Each wall event has a rigid partner in full."""
        blocks = self.maps // BLOCK_MAPS
        if not 0 <= i < blocks:
            raise IndexError(i)
        targeted = tuple(n // blocks + (i < n % blocks) for n in self.counts[1:])
        return (BLOCK_MAPS * 8 - sum(targeted), *targeted)


BLOCK_MAPS = 16_384
CURRENT = Profile("current", BLOCK_MAPS, 3, (98_304, 10_486, 9_175, 13_107))
FULL = Profile("full", 4 * BLOCK_MAPS, 6, (471_859, 15_729, 15_729, 20_971))
PROFILES = {p.name: p for p in (FULL, CURRENT)}


def add_scale(parser):
    parser.add_argument(
        "--scale",
        "--data-size",
        choices=tuple(PROFILES),
        default="full",
        help="Select full (524,288 episodes) or current (131,072).",
    )


def check_profile(folder, profile):
    meta = ds.manifest(folder)
    split = meta["splits"]["train"]
    if (meta.get("profile"), split["maps"], split["episodes"]) != (
        profile.name,
        profile.maps,
        profile.episodes,
    ):
        raise ValueError(f"Expected the {profile.name} dataset at {folder}. Check --scale.")
    if meta.get("augmentation", {}).get("episodes") != dict(zip(LABELS, profile.counts)):
        raise ValueError(f"Incorrect training mixture for {profile.name} at {folder}.")
    return meta
