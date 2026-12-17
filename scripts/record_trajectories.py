"""Run the missions of the trajectory maps with the trained policies and record them.

The files in results/reproduced/trajectories have the form of those in results/paper/trajectories.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import torch

from uav_aoi.experiments import Case
from uav_aoi.network import mask_logits, sample_movements
from uav_aoi.policies import EVALUATION_SEED, MissionBatch, load_policy

# (region, scheme): (training run of the policy, test sequence)
MISSIONS = {
    ("beijing", "transformer_drl"): (2028, 7),
    ("beijing", "llm_guided_drl"): (2028, 7),
    ("san_francisco", "transformer_drl"): (2028, 12),
    ("san_francisco", "llm_guided_drl"): (2026, 12),
    ("porto", "transformer_drl"): (2027, 20),
    ("porto", "llm_guided_drl"): (2026, 20),
}


@torch.no_grad()
def record(policy, sequence):
    """Metrics of the mission, paths of the UAVs, and state of the PoIs at the end."""
    settings, network = load_policy(policy)
    environment = MissionBatch(settings, "test", sequence, 1).missions[0]
    torch.manual_seed(EVALUATION_SEED + sequence)
    state, memory, metrics = environment.observe(), network.initial_memory(1), None
    paths = [environment.uav_position.copy()]
    while metrics is None:
        logits, _, memory = network(torch.from_numpy(state["observation"])[None], memory)
        action = sample_movements(mask_logits(logits, torch.from_numpy(state["feasible"])[None]))[0]
        state, _, _, metrics = environment.step(action.tolist())
        paths.append(environment.uav_position.copy())
    pois = environment.poi_summary()
    return {
        "metrics": metrics,
        "paths": [[position[u].tolist() for position in paths] for u in range(settings.environment.num_uavs)],
        "poi_kappa": pois["kappa"].tolist(),
        "poi_chi": pois["chi"].tolist(),
        "collected": pois["collected"].nonzero()[0].tolist(),
        "over_threshold": pois["over_threshold"].nonzero()[0].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", type=Path, default=Path("policies"), help="folder of the trained policies")
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/trajectories"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for (region, scheme), (seed, sequence) in MISSIONS.items():
        mission = {"region": region, "scheme": scheme, "seed": seed, "sequence": sequence,
                   **record(arguments.policies / (Case(scheme, region, seed=seed).policy + ".pt"), sequence)}
        path = arguments.output / ("%s_%s.json" % (region, scheme))
        path.write_text(json.dumps(mission) + "\n")
        print("%-44s kappa %.4f, chi %.4f" % (path, mission["metrics"]["kappa"], mission["metrics"]["chi"]))


if __name__ == "__main__":
    main()
