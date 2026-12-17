"""Evaluate the schemes on the 32 test sequences and compare the results with those of the paper.

    python scripts/evaluate.py fleet         fleet size U
    python scripts/evaluate.py threshold     AoI threshold
    python scripts/evaluate.py packet        packet size
    python scripts/evaluate.py profiles      semantic profiles
    python scripts/evaluate.py regions       all schemes in the three regions

The results are appended to results/reproduced/metrics.csv. An interrupted evaluation continues with the missing cases.
"""
import argparse
import multiprocessing
from functools import partial
from pathlib import Path

import _path  # noqa: F401
import torch

from uav_aoi.baselines import evaluate_baseline
from uav_aoi.experiments import BASELINES, COMPARED, LEARNED, append_row, cases, read_table
from uav_aoi.policies import evaluate_policy, load_policy
from uav_aoi.regions import REGIONS


def evaluate(case, policies):
    """Mean metrics of one case on the test sequences."""
    if case.scheme in BASELINES:
        return case, evaluate_baseline(case.scheme, case.settings().environment)
    settings, network = load_policy(policies / (case.policy + ".pt"))
    settings.environment = case.settings().environment
    return case, evaluate_policy(network, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=("fleet", "threshold", "packet", "profiles", "regions"))
    schemes = tuple(dict.fromkeys(COMPARED + LEARNED))
    parser.add_argument("--schemes", nargs="+", choices=schemes, metavar="scheme",
                        help="selection of " + ", ".join(schemes) + " (default: all of the experiment)")
    parser.add_argument("--regions", nargs="+", choices=tuple(REGIONS), metavar="region",
                        help="selection of " + ", ".join(REGIONS) + " (default: all of the experiment)")
    parser.add_argument("--policies", type=Path, default=Path("policies"), help="folder of the trained policies")
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/metrics.csv"))
    parser.add_argument("--jobs", type=int, default=1, help="number of parallel processes")
    arguments = parser.parse_args()

    finished, paper = read_table(arguments.output), read_table("results/paper/metrics.csv")
    open_cases = [c for c in cases(arguments.experiment, arguments.schemes, arguments.regions) if c not in finished]
    missing = sorted({c.policy for c in open_cases if c.scheme in LEARNED
                      and not (arguments.policies / (c.policy + ".pt")).exists()})
    if missing:
        raise SystemExit("%s lacks %d policies, for example %s.pt (see scripts/download_policies.py)"
                         % (arguments.policies, len(missing), missing[0]))

    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for case, metrics in pool.imap_unordered(partial(evaluate, policies=arguments.policies), open_cases):
            append_row(arguments.output, case, metrics)
            print("%-17s %-13s U=%d Gamma=%3g Delta=%.1f%s" % (
                case.scheme, case.region, case.num_uavs, case.aoi_threshold, case.packet_size,
                " run %d" % case.seed if case.seed else " " * 9), end="")
            for key, value in metrics.items():
                print("  %s %.4f (%.4f)" % (key, value, paper[case][key]), end="")
            print(flush=True)


if __name__ == "__main__":
    main()
