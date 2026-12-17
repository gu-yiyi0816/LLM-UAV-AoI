"""Compare reproduced results with the recorded results of the paper.

    python scripts/compare_results.py
"""
import argparse
from pathlib import Path

import _path  # noqa: F401

from uav_aoi.environment import METRICS
from uav_aoi.experiments import read_table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/reproduced"))
    table, paper = read_table(parser.parse_args().results / "metrics.csv"), read_table("results/paper/metrics.csv")
    groups = {}
    for case, metrics in table.items():
        groups.setdefault(case.scheme, []).append([abs(metrics[key] - paper[case][key]) for key in METRICS])
    print("%d of %d results of the paper\n" % (len(table), len(paper)))
    print("%-17s %7s %11s   largest difference" % ("scheme", "results", "identical*"))
    print("%-37s" % "" + "".join("%10s" % key for key in METRICS))
    for scheme, differences in groups.items():
        identical = sum(max(row) < 5e-5 for row in differences)
        print("%-17s %7d %11d " % (scheme, len(differences), identical)
              + "".join("%10.5f" % max(column) for column in zip(*differences)))
    print("\n* to four decimals in all metrics")


if __name__ == "__main__":
    main()
