"""Schemes and experiments of the paper, and the table that holds their results.

A row of the table is the mean over the test missions of one scheme in one setting. The learned schemes have one
row per training run (``seed``).
"""
import csv
from dataclasses import dataclass, replace
from pathlib import Path

from .baselines import SCHEMES as BASELINES
from .environment import METRICS
from .settings import ROOT, Settings

SEEDS = (2026, 2027, 2028)
SWEEP_REGIONS = ("beijing", "san_francisco")
FLEET_SIZES = (1, 2, 3, 4, 5, 6, 7, 8)
AOI_THRESHOLDS = (40, 50, 60, 70, 80, 90, 100, 110, 120)
PACKET_SIZES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)

# Learned schemes, each with a file in configs/. The last four replace the LLM-generated profile.
LEARNED = ("llm_guided_drl", "transformer_drl",
           "profile_uniform", "profile_random", "profile_shuffled", "profile_optimized")
COMPARED = ("llm_guided_drl", "transformer_drl", *BASELINES)

COLUMNS = ("scheme", "region", "num_uavs", "aoi_threshold", "packet_size", "seed")


@dataclass(frozen=True)
class Case:
    """One scheme in one setting. ``seed`` is the training run of a learned scheme."""
    scheme: str
    region: str
    num_uavs: int = 3
    aoi_threshold: float = 100.0
    packet_size: float = 1.0
    seed: int = None

    @property
    def policy(self):
        """Name of the trained policy. The sweeps over the threshold and the packet size use the default policy."""
        return "%s_%s_u%d_seed%d" % (self.scheme, self.region, self.num_uavs, self.seed)

    def settings(self):
        """Settings from the configuration file of the scheme with the values of this case."""
        settings = Settings() if self.scheme in BASELINES else Settings.load(ROOT / "configs" / (self.scheme + ".json"))
        settings.environment = replace(settings.environment, region=self.region, num_uavs=self.num_uavs,
                                       aoi_threshold=float(self.aoi_threshold), packet_size=float(self.packet_size))
        if self.seed is not None:
            settings.training.seed = self.seed
            settings.guidance.profile = settings.guidance.profile.format(seed=self.seed)
        return settings


def cases(experiment, schemes=None, regions=None):
    """All cases of an experiment: fleet, threshold, packet, profiles, or regions."""
    grid, compared, where = [{}], COMPARED, SWEEP_REGIONS
    if experiment == "fleet":
        grid = [{"num_uavs": u} for u in FLEET_SIZES]
    elif experiment == "threshold":
        grid = [{"aoi_threshold": float(g)} for g in AOI_THRESHOLDS]
    elif experiment == "packet":
        grid = [{"packet_size": d} for d in PACKET_SIZES]
    elif experiment == "profiles":
        compared = LEARNED
    elif experiment == "regions":
        where = ("beijing", "san_francisco", "porto")
    else:
        raise ValueError("unknown experiment %r" % experiment)
    return [Case(scheme, region, seed=seed, **point)
            for region in where if not regions or region in regions
            for scheme in compared if not schemes or scheme in schemes
            for point in grid for seed in (SEEDS if scheme in LEARNED else (None,))]


def read_table(path):
    """Results as a dictionary from cases to their metrics."""
    table = {}
    if Path(path).exists():
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                case = Case(row["scheme"], row["region"], int(row["num_uavs"]), float(row["aoi_threshold"]),
                            float(row["packet_size"]), int(row["seed"]) if row["seed"] else None)
                table[case] = {key: float(row[key]) for key in METRICS}
    return table


def append_row(path, case, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(COLUMNS + METRICS)
        writer.writerow(["" if getattr(case, c) is None else getattr(case, c) for c in COLUMNS]
                        + [metrics[key] for key in METRICS])


def average(table, case):
    """Metrics of a case, averaged over the training runs of a learned scheme."""
    runs = [replace(case, seed=s) for s in SEEDS] if case.scheme in LEARNED else [case]
    return {key: sum(table[r][key] for r in runs) / len(runs) for key in METRICS}
