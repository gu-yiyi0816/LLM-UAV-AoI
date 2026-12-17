"""Movement policy and value function of the fleet."""
import torch
from torch import nn

from .transformer import GatedTransformerXL

WIDTH = 256
MASKED_LOGIT = -99999.0


class PolicyNetwork(nn.Module):
    """Encoder and GTrXL shared by all UAVs, with one movement head and one value head per UAV.

    ``prior_scale`` is the training-progress attenuation delta(z) of the action prior. It is 0 for a policy that
    was trained past the end of the attenuation.
    """

    def __init__(self, observation_size, num_actions, num_uavs, bias_weight=0.0, num_layers=2, memory_length=20,
                 gate_bias=2.0):
        super().__init__()
        self.observation_size, self.num_actions, self.num_uavs = observation_size, num_actions, num_uavs
        self.bias_weight = bias_weight
        self.prior_scale = 1.0
        self.encoder = nn.Sequential(nn.Linear(observation_size, 512), nn.LeakyReLU(),
                                     nn.Linear(512, WIDTH), nn.LeakyReLU())
        self.transformer = GatedTransformerXL(WIDTH, num_layers, memory_length, gate_bias=gate_bias)
        self.movement = nn.ModuleList(nn.Linear(WIDTH, num_actions) for _ in range(num_uavs))
        self.value = nn.ModuleList(nn.Linear(WIDTH, 1) for _ in range(num_uavs))

    def initial_memory(self, batch):
        """Memory of shape (U, layers + 1, L, batch, width)."""
        return torch.stack([self.transformer.initial_memory(batch) for _ in range(self.num_uavs)])

    def forward(self, observation, memory):
        """Movement logits (U, batch, |A|) before masking, values (U, batch), and the updated memory.

        ``observation`` has the shape (batch, U, size). Each UAV uses only its own observation and memory.
        """
        logits, values, memories = [], [], []
        for u in range(self.num_uavs):
            features, updated = self.transformer(self.encoder(observation[:, u]), memory[u])
            logits.append(self.movement[u](features) + self._semantic_bias(observation[:, u]))
            values.append(self.value[u](features).squeeze(1))
            memories.append(updated)
        return torch.stack(logits), torch.stack(values), torch.stack(memories)

    def _semantic_bias(self, observation):
        """Adaptive bias beta_u b_u with beta_u = delta(z) (beta_b + beta_rho rho* + beta_Q Q*)."""
        if self.bias_weight == 0.0:
            return 0.0
        guidance = observation[:, -(4 + self.num_actions):]
        urgency, backlog = guidance[:, 2].clamp(0.0, 1.0), guidance[:, 3].clamp(0.0, 1.0)
        strength = (0.35 + 0.65 * (0.7 * urgency + 0.3 * backlog)).clamp(0.0, 1.0)
        return (self.bias_weight * strength).unsqueeze(-1) * self.prior_scale * guidance[:, 4:]


def mask_logits(logits, feasible):
    """Exclude infeasible displacements. ``logits`` is (U, batch, |A|) and ``feasible`` is (batch, U, |A|)."""
    return logits.masked_fill(~feasible.transpose(0, 1), MASKED_LOGIT)


def sample_movements(logits):
    """Sample one displacement per UAV from the masked logits, returned as (batch, U)."""
    return torch.stack([torch.softmax(l, dim=1).multinomial(1).squeeze(1) for l in logits], dim=1)
