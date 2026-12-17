"""Simulation of several missions side by side, storage of trained policies, and their evaluation."""
import numpy as np
import torch

from .environment import SPLITS, CrowdsensingEnvironment, displacement_table, mean_metrics, observation_size
from .guidance import load_profile
from .network import PolicyNetwork, mask_logits, sample_movements
from .settings import Settings, prior_attenuation

EVALUATION_SEED = 4096


class MissionBatch:
    """Independent missions that advance together. A finished mission restarts at once."""

    def __init__(self, settings, split, seed, count):
        guidance = settings.guidance
        profile = load_profile(guidance.profile_file, guidance.profile) if guidance.enabled else None
        self.missions = [CrowdsensingEnvironment(settings.environment, profile, split, seed + i) for i in range(count)]

    def __len__(self):
        return len(self.missions)

    def reset(self):
        return self._stack([mission.reset() for mission in self.missions])

    def step(self, actions):
        """Execute the displacements (missions, U) and return observations, credits, end flags, and metrics."""
        observations, credits, done, metrics = [], [], [], []
        for mission, action in zip(self.missions, actions.tolist()):
            observation, credit, ended, result = mission.step(action)
            observations.append(mission.reset() if ended else observation)
            credits.append(credit)
            done.append(ended)
            metrics.append(result)
        return self._stack(observations), torch.tensor(np.stack(credits), dtype=torch.float32), torch.tensor(done), metrics

    @staticmethod
    def _stack(observations):
        return {key: torch.from_numpy(np.stack([o[key] for o in observations])) for key in observations[0]}


def build_network(settings):
    environment, training = settings.environment, settings.training
    num_actions = len(displacement_table(1.0, 1.0))
    return PolicyNetwork(observation_size(environment, num_actions), num_actions, environment.num_uavs,
                         bias_weight=settings.guidance.bias_weight if settings.guidance.enabled else 0.0,
                         num_layers=training.num_layers, memory_length=training.rollout_length,
                         gate_bias=training.gate_bias)


def save_policy(path, network, settings, step):
    """Store the deployed actor (without the value heads), the settings, and the training step of the policy."""
    actor = {name: value.clone() for name, value in network.state_dict().items() if not name.startswith("value.")}
    torch.save({"settings": settings.to_dict(), "step": step, "actor": actor}, path)


def load_policy(path):
    """Return the settings and the network of a stored policy with the attenuation of its training step."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    settings = Settings.from_dict(stored["settings"])
    network = build_network(settings)
    missing, unexpected = network.load_state_dict(stored["actor"], strict=False)
    if unexpected or any(not name.startswith("value.") for name in missing):
        raise ValueError("%s does not fit the network: missing %s, unexpected %s" % (path, missing, unexpected))
    network.prior_scale = prior_attenuation(settings.guidance, stored["step"] / settings.training.total_steps)
    return settings, network.eval()


@torch.no_grad()
def run_missions(network, missions, seed=EVALUATION_SEED):
    """Run one mission per environment with displacements sampled from the policy and return their metrics."""
    torch.manual_seed(seed)
    observation, memory = missions.reset(), network.initial_memory(len(missions))
    metrics = [None] * len(missions)
    while None in metrics:
        logits, _, memory = network(observation["observation"], memory)
        actions = sample_movements(mask_logits(logits, observation["feasible"]))
        observation, _, _, results = missions.step(actions)
        metrics = [old or new for old, new in zip(metrics, results)]
    return metrics


def evaluate_policy(network, settings, split="test", seed=EVALUATION_SEED):
    """Mean metrics of a policy on the fixed arrival sequences of a split."""
    return mean_metrics(run_missions(network, MissionBatch(settings, split, seed, SPLITS[split][1]), seed))
