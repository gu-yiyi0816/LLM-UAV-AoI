"""Search the profile weights of ES-Priority in simulation.

The cost of a profile is the threshold-AoI cost of ES-Priority on the validation sequences of Beijing and San Francisco.
The search uses 332 profile evaluations:

  1. the LLM-generated profile, the uniform profile, and 96 uniformly drawn profiles,
  2. twelve log-normal perturbations of each of the four best profiles,
  3. a natural evolution strategy in the log domain that starts from the best of these profiles (171 evaluations), and
  4. five sampling repetitions of the best sampled profile, the best profile of the evolution strategy, and its final
     mean, since ES-Priority samples its displacements. The profile with the lowest mean cost is selected.

    python scripts/search_profile.py --jobs 8
"""
import argparse
import json
import multiprocessing
from pathlib import Path

import _path  # noqa: F401
import numpy as np

from uav_aoi.baselines import run_baseline
from uav_aoi.environment import SPLITS
from uav_aoi.guidance import PROFILE_MAX, PROFILE_MIN, load_profile
from uav_aoi.settings import EnvironmentSettings

REGIONS = ("beijing", "san_francisco")
KEYS = ("urgency_weight", "over_threshold_weight", "backlog_weight", "collect_weight", "distance_weight",
        "energy_distance_weight")
ITERATIONS, PAIRS, SIGMA, STEP_SIZE = 10, 8, 0.15, 0.3      # evolution strategy


def to_profile(weights):
    return {key: float(round(np.clip(w, PROFILE_MIN, PROFILE_MAX), 3)) for key, w in zip(KEYS, weights)}


def to_weights(profile):
    return np.array([profile[key] for key in KEYS])


def mission_cost(region, sequence, repetition, profile):
    stream = 3000 + sequence + 1000 * repetition
    return run_baseline("es_priority", EnvironmentSettings(region=region), "validation", sequence, stream, profile)["kappa"]


class CostFunction:
    """Mean validation costs of a list of profiles."""

    def __init__(self, pool):
        self.pool = pool

    def __call__(self, profiles, repetitions=1):
        missions = [(region, sequence, repetition, profile) for profile in profiles for region in REGIONS
                    for repetition in range(repetitions) for sequence in range(SPLITS["validation"][1])]
        costs = self.pool.starmap(mission_cost, missions, chunksize=1)
        return np.reshape(costs, (len(profiles), len(REGIONS), -1)).mean(axis=2).mean(axis=1)


def sample_profiles(cost):
    """Best of the reference, random, and perturbed profiles."""
    rng = np.random.RandomState(7)
    profiles = [load_profile("profiles/semantic_profiles.json"), load_profile("profiles/reference_profiles.json", "uniform")]
    profiles += [to_profile(rng.uniform(PROFILE_MIN, PROFILE_MAX, 6)) for _ in range(96)]
    costs = cost(profiles)
    perturbed = [to_profile(np.exp(np.log(to_weights(profiles[k])) + rng.normal(0.0, 0.3, 6)))
                 for k in np.argsort(costs)[:4] for _ in range(12)]
    profiles, costs = profiles + perturbed, np.concatenate([costs, cost(perturbed)])
    best = int(np.argmin(costs))
    print("best sampled profile: cost %.2f, %s" % (costs[best], profiles[best]), flush=True)
    return profiles[best]


def evolve(cost, start, iterations=ITERATIONS):
    """Natural evolution strategy with rank-based fitness shaping. Returns the best profile and the final mean."""
    rng = np.random.RandomState(11)
    mean = np.log(to_weights(start))
    best, best_cost = start, cost([start])[0]
    for iteration in range(1, iterations + 1):
        noise = rng.randn(PAIRS, len(KEYS))
        population = [to_profile(np.exp(x)) for x in np.vstack([mean + SIGMA * noise, mean - SIGMA * noise])]
        costs = cost(population)
        if costs.min() < best_cost:
            best, best_cost = population[int(np.argmin(costs))], costs.min()
        utility = 0.5 - np.argsort(np.argsort(costs)) / (2 * PAIRS - 1)
        gradient = ((utility[:PAIRS] - utility[PAIRS:])[:, None] * noise).sum(axis=0) / (2 * PAIRS * SIGMA)
        mean = np.clip(mean + STEP_SIZE * SIGMA * gradient, np.log(PROFILE_MIN), np.log(PROFILE_MAX))
        center = to_profile(np.exp(mean))
        center_cost = cost([center])[0]
        if center_cost < best_cost:
            best, best_cost = center, center_cost
        print("iteration %d: cost of the mean %.2f, of the best member %.2f, lowest %.2f"
              % (iteration, center_cost, costs.min(), best_cost), flush=True)
    return best, center


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1, help="number of parallel processes")
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/profile_search.json"))
    arguments = parser.parse_args()
    with multiprocessing.Pool(arguments.jobs) as pool:
        cost = CostFunction(pool)
        sampled = sample_profiles(cost)
        candidates = [sampled, *evolve(cost, sampled)]
        costs = cost(candidates, repetitions=5)
    names = ("best sampled profile", "best profile of the evolution strategy", "final mean of the evolution strategy")
    for name, profile, value in zip(names, candidates, costs):
        print("%s: mean cost %.2f, %s" % (name, value, profile))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps({"profiles": {"optimized": candidates[int(np.argmin(costs))]}}, indent=2) + "\n")
    print("selected profile written to %s" % arguments.output)


if __name__ == "__main__":
    main()
