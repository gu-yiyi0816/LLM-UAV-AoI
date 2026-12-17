"""Print the result tables of the paper (Tables III to V) from stored results.

    python scripts/print_tables.py
    python scripts/print_tables.py --results results/reproduced
"""
import argparse
import csv
from pathlib import Path
from statistics import fmean

import _path  # noqa: F401

from uav_aoi.experiments import COMPARED, SWEEP_REGIONS, Case, average, read_table

NAMES = {
    "llm_guided_drl": "Proposed", "transformer_drl": "Transformer DRL", "es_priority": "ES-Priority",
    "cluster_rr": "Cluster-RR", "max_aoi": "Max-AoI", "bd_greedy": "BD-Greedy", "random": "Random",
}
PROFILES = {
    "transformer_drl": "Transformer DRL (no guidance)", "profile_uniform": "Uniform profile",
    "profile_random": "Random profiles", "profile_shuffled": "Shuffled profiles",
    "llm_guided_drl": "LLM-generated profile", "profile_optimized": "Numerically optimized profile",
}
DIGITS = {"kappa": 2, "omega": 2, "chi": 3, "zeta": 3}
PROCESSOR = "AMD EPYC 9T95"  # processor of Table V


def print_table(title, table, names, regions, metrics):
    print(title)
    print("%-30s" % "" + "".join(region.center(8 * len(metrics)) for region in regions))
    print("%-30s" % "Scheme" + "".join("%8s" % metric for _ in regions for metric in metrics))
    for scheme, name in names.items():
        print("%-30s" % name, end="")
        for region in regions:
            row = average(table, Case(scheme, region))
            print("".join("%8.*f" % (DIGITS[metric], row[metric]) for metric in metrics), end="")
        print()
    print()


def print_times(path, regions):
    """Table V, the mean over training runs and repetitions on the processor of the paper (otherwise all rows)."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    rows = [row for row in rows if row["processor"].startswith(PROCESSOR)] or rows
    times = {}
    for row in rows:
        times.setdefault((row["scheme"], row["region"]), []).append(float(row["mean_ms"]))
    print("Table V: computation time of one decision (ms), %s" % ", ".join(sorted({row["processor"] for row in rows})))
    print("%-30s" % "Scheme" + "".join("%15s" % region for region in regions))
    for scheme in COMPARED:
        print("%-30s" % NAMES[scheme] + "".join("%15.2f" % fmean(times[scheme, region]) for region in regions))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/paper"))
    results, regions = parser.parse_args().results, (*SWEEP_REGIONS, "porto")
    table = read_table(results / "metrics.csv")
    print_table("Table III: semantic profiles", table, PROFILES, SWEEP_REGIONS, ("kappa", "omega", "chi", "zeta"))
    print_table("Table IV: sensing regions", table, {scheme: NAMES[scheme] for scheme in COMPARED},
                regions, ("kappa", "chi", "zeta"))
    if (results / "decision_time.csv").exists():
        print_times(results / "decision_time.csv", regions)


if __name__ == "__main__":
    main()
