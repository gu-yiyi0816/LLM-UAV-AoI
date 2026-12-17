"""Measure the computation time of one movement decision of every scheme in the three regions (Table V).

    python scripts/download_policies.py regions
    python scripts/measure_time.py

A decision comprises the feasible displacements of a UAV, the observation or the PoI features that the scheme uses,
and the selection of the displacement. All computations run on a single CPU core, and the simulation of the slot itself
is not part of the measured time. The times depend on the processor and are written to
results/reproduced/decision_time.csv.
"""
import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch

from uav_aoi.baselines import SAMPLING_SCHEMES, SCHEMES
from uav_aoi.environment import CrowdsensingEnvironment
from uav_aoi.experiments import LEARNED, cases
from uav_aoi.guidance import load_profile
from uav_aoi.network import mask_logits, sample_movements
from uav_aoi.policies import load_policy

COLUMNS = ("scheme", "region", "seed", "processor", "decisions", "mean_ms", "median_ms")


def learned_controller(case, policies, sequence):
    """Environment and decision function of a trained policy."""
    settings, network = load_policy(policies / (case.policy + ".pt"))
    guidance = settings.guidance
    profile = load_profile(guidance.profile_file, guidance.profile) if guidance.enabled else None
    environment = CrowdsensingEnvironment(case.settings().environment, profile, "test", sequence)
    memory = network.initial_memory(1)

    def decide():
        nonlocal memory
        observation = environment.observe()
        logits, _, memory = network(torch.from_numpy(observation["observation"])[None], memory)
        return sample_movements(mask_logits(logits, torch.from_numpy(observation["feasible"])[None]))[0].tolist()
    return environment, decide


def reference_controller(case, sequence):
    """Environment and decision function of a reference scheme. Only ES-Priority uses the observation."""
    uses_observation = case.scheme == "es_priority"
    profile = load_profile("profiles/reference_profiles.json", "optimized") if uses_observation else None
    environment = CrowdsensingEnvironment(case.settings().environment, profile, "test", sequence)
    stream = (np.random.default_rng(sequence),) if case.scheme in SAMPLING_SCHEMES else ()
    controller = SCHEMES[case.scheme](environment, *stream)

    def decide():
        return controller.act(environment.observe() if uses_observation else {"feasible": environment.feasible})
    return environment, decide


@torch.no_grad()
def decision_times(case, policies, missions):
    """Computation time (ms) per UAV in every slot of several test missions, after one mission for the warm-up."""
    times = []
    for sequence in range(-1, missions):
        environment, decide = (learned_controller(case, policies, max(sequence, 0)) if case.scheme in LEARNED
                               else reference_controller(case, max(sequence, 0)))
        done = False
        while not done:
            start = time.perf_counter()
            environment._update_feasible()
            actions = decide()
            elapsed = time.perf_counter() - start
            if sequence >= 0:
                times.append(1000 * elapsed / case.num_uavs)
            _, _, done, _ = environment.step(actions)
    return times


def processor_name():
    """Model name of the processor (Linux), otherwise the name that Python reports."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", type=Path, default=Path("policies"), help="folder of the trained policies")
    parser.add_argument("--missions", type=int, default=8, help="measured test missions of a scheme or training run")
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/decision_time.csv"))
    arguments = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    processor, rows = processor_name(), []
    print("Computation time of one decision on one core, %s\n" % processor)
    print("%-17s %-13s %5s %10s %10s" % ("scheme", "region", "run", "mean (ms)", "median (ms)"))
    for case in cases("regions"):
        times = decision_times(case, arguments.policies, arguments.missions)
        rows.append((case.scheme, case.region, case.seed or "", processor, len(times) * case.num_uavs,
                     "%.4f" % statistics.fmean(times), "%.4f" % statistics.median(times)))
        print("%-17s %-13s %5s %10s %10s" % (*rows[-1][:3], *rows[-1][5:]), flush=True)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with open(arguments.output, "w", newline="") as file:
        csv.writer(file).writerows([COLUMNS] + rows)


if __name__ == "__main__":
    main()
