"""Exploration signals of the offline training: geometry novelty, identity prediction, and RND.

All signals use only the observations of the UAVs. They are switched off after the training.
Geometry novelty and identity prediction follow the code release of "Ensuring Threshold AoI for UAV-Assisted Mobile
Crowdsensing by Multi-Agent Deep Reinforcement Learning with Transformer"
(https://github.com/BIT-MCS/DRL-UCS-AoI-Threshold).
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

NEIGHBORS = 10              # number of visited positions that determine the geometry novelty
RND_SCALE = 0.02            # prediction error at which the RND factor reaches 1
RND_RANGE = (0.3, 1.0)

# Extents that turn the relative position of the nearest PoI into coordinate units.
POSITION_SCALE = {"beijing": (78.244, 40.56), "san_francisco": (66.8, 44.91), "porto": (66.8, 44.91)}


def _xavier(network):
    for layer in network.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return network


class RandomNetworkDistillation(nn.Module):
    """Error of a trained network that predicts the output of a fixed random network."""

    def __init__(self, observation_size):
        super().__init__()

        def network():
            return _xavier(nn.Sequential(nn.Linear(observation_size, 256), nn.LeakyReLU(),
                                         nn.Linear(256, 256), nn.LeakyReLU(), nn.Linear(256, 64)))

        self.predictor, self.target = network(), network().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-5)

    def forward(self, observation):
        error = (self.predictor(observation) - self.target(observation)).pow(2).sum(dim=-1)
        return (error / RND_SCALE).clamp(*RND_RANGE)

    def fit(self, observations):
        batches = DataLoader(TensorDataset(observations), batch_size=128, shuffle=True)
        for _ in range(10):
            for batch, in batches:
                loss = F.mse_loss(self.predictor(batch), self.target(batch))
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


class IdentityPrediction(nn.Module):
    """Probability that an observation is attributed to the UAV that made it.

    The first 2U entries of the observation are left out.
    """

    def __init__(self, observation_size, num_uavs):
        super().__init__()
        self.num_uavs = num_uavs
        self.network = _xavier(nn.Sequential(nn.Linear(observation_size - 2 * num_uavs, 256), nn.ReLU(),
                                             nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, num_uavs)))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-5)

    def forward(self, observation):
        return torch.softmax(self.network(observation[..., 2 * self.num_uavs:]), dim=-1)

    def fit(self, observations, uavs):
        identity = F.one_hot(uavs, self.num_uavs).float()
        for index in torch.randperm(len(observations)).split(256):
            logits = self.network(observations[index, 2 * self.num_uavs:])
            probability, log_probability = torch.softmax(logits, dim=1), torch.log_softmax(logits, dim=1)
            entropy = -(log_probability * probability).sum(dim=-1)
            loss = torch.sum(F.cross_entropy(probability, identity[index], reduction="none") + 0.05 * entropy)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()


class ExplorationNetworks(nn.Module):
    def __init__(self, observation_size, num_uavs):
        super().__init__()
        self.num_uavs = num_uavs
        self.rnd = RandomNetworkDistillation(observation_size)
        self.identity = IdentityPrediction(observation_size, num_uavs)

    @torch.no_grad()
    def forward(self, observation):
        """RND factor and identity probability (batch, U) of the observations (batch, U, size)."""
        uavs = range(self.num_uavs)
        rnd = torch.stack([self.rnd(observation[:, u]) for u in uavs], dim=1)
        identity = torch.stack([self.identity(observation[:, u])[:, u] for u in uavs], dim=1)
        return rnd, identity

    def fit(self, observation):
        """Train both networks on the observations (slots, batch, U, size) of a rollout."""
        uavs = torch.arange(self.num_uavs).expand(observation.shape[:-1]).flatten()
        observation = observation.flatten(0, -2)
        self.rnd.fit(observation)
        self.identity.fit(observation, uavs)


class GeometryNovelty:
    """Mean distance between the position of a UAV and the nearest positions visited by the fleet in the mission."""

    def __init__(self, region, num_uavs):
        self.scale = torch.tensor(POSITION_SCALE[region])
        self.num_uavs = num_uavs
        self.visited = []       # one tensor (batch, 2) per UAV and slot

    def _positions(self, observation):
        """Position relative to the nearest PoI (batch, U, 2)."""
        first_poi = 2 + 5 * (self.num_uavs - 1)
        return observation[:, :, first_poi:first_poi + 2] * self.scale

    def restart(self, observation):
        self.visited = list(self._positions(observation).unbind(1))

    def __call__(self, observation):
        """Novelty (batch, U) of the new positions, which are then added to the visited ones."""
        positions = self._positions(observation)
        novelty = torch.zeros(positions.shape[:2])
        if len(self.visited) >= 5 * self.num_uavs:
            visited = torch.stack(self.visited)
            for u in range(self.num_uavs):
                distance = torch.norm(visited - positions[:, u], dim=2)
                nearest = distance.topk(min(NEIGHBORS, len(visited)), dim=0, largest=False).values
                novelty[:, u] = nearest.transpose(0, 1).mean(dim=-1)
        self.visited.extend(positions.unbind(1))
        return novelty
