"""Train a policy with parallel rollout workers.

    python scripts/train.py llm_guided_drl beijing --num-uavs 3 --seed 2026

The folder runs/ receives the settings (.json), the validation curve (.csv), and the policy with the lowest
validation cost (.pt). The first argument names a file of the folder configs/.
"""
import argparse
from pathlib import Path

import _path  # noqa: F401

from uav_aoi.experiments import Case
from uav_aoi.policies import evaluate_policy, load_policy
from uav_aoi.regions import REGIONS
from uav_aoi.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scheme", choices=sorted(path.stem for path in Path("configs").glob("*.json")))
    parser.add_argument("region", choices=tuple(REGIONS))
    parser.add_argument("--num-uavs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026, help="training run (2026, 2027, and 2028 in the paper)")
    parser.add_argument("--steps", type=int,
                        help="environment steps (default: 4 million, at least the validation interval of 25000)")
    parser.add_argument("--workers", type=int, help="number of rollout workers (default: 4)")
    parser.add_argument("--worker-cpus", type=int, help="CPU cores per rollout worker (default: 2)")
    parser.add_argument("--learner-cpus", type=int, help="CPU threads of the learner (default: 2)")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    arguments = parser.parse_args()

    case = Case(arguments.scheme, arguments.region, arguments.num_uavs, seed=arguments.seed)
    settings = case.settings()
    for name, value in (("total_steps", arguments.steps), ("num_workers", arguments.workers),
                        ("worker_cpus", arguments.worker_cpus), ("learner_cpus", arguments.learner_cpus)):
        if value is not None:
            setattr(settings.training, name, value)
    path = arguments.output / case.policy
    train(settings, path)

    settings, network = load_policy(path.with_suffix(".pt"))
    print("test:", ", ".join("%s %.4f" % item for item in evaluate_policy(network, settings).items()))


if __name__ == "__main__":
    main()
