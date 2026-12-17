"""Off-policy actor-critic learner with V-trace corrections and the semantic guidance loss."""
import torch

from .exploration import ExplorationNetworks
from .network import mask_logits
from .policies import build_network
from .settings import linear_schedule, prior_attenuation


def v_trace(log_ratio, discount, reward, value, last_value):
    """Value targets and weighted policy-gradient advantages (time is the first dimension)."""
    ratio = torch.exp(log_ratio)
    clipped = ratio.clamp(max=1.0)
    difference = clipped * (reward + discount * torch.cat([value[1:], last_value[None]]) - value)
    correction, corrections = torch.zeros_like(last_value), []
    for t in reversed(range(len(value))):
        correction = difference[t] + discount[t] * clipped[t] * correction
        corrections.append(correction)
    target = value + torch.stack(corrections[::-1])
    weight = clipped * 0.99 + (1 - 0.99) * ratio
    advantage = reward + discount * torch.cat([target[1:], last_value[None]]) - value
    return target, weight * advantage


def guidance_loss(prior, feasible, log_policy, temperature, gate):
    """Cross-entropy between the target distribution of the action prior and the policy, summed over the UAVs.

    Slots whose prior does not exceed the gate in magnitude are left out. All inputs are (slots, U, batch, |A|).
    """
    active = prior.abs().masked_fill(~feasible, 0.0).amax(dim=-1) > gate
    target = torch.softmax((prior / temperature).masked_fill(~feasible, float("-inf")), dim=-1)
    cross_entropy = -(target * log_policy.masked_fill(~feasible, 0.0)).sum(dim=-1)
    return ((cross_entropy * active).sum(dim=(0, 2)) / active.sum(dim=(0, 2)).clamp(min=1)).sum()


class Learner:
    def __init__(self, settings):
        self.settings = settings
        torch.manual_seed(settings.training.seed)
        self.network = build_network(settings).train()
        self.exploration = ExplorationNetworks(self.network.observation_size, self.network.num_uavs)
        self.optimizer = torch.optim.RMSprop(self.network.parameters(), lr=settings.training.learning_rate[0],
                                             alpha=0.99, eps=1e-5)

    def parameters(self):
        """Copy of the parameters that the rollout workers need."""
        return ({name: value.clone() for name, value in self.network.state_dict().items()},
                {name: value.clone() for name, value in self.exploration.state_dict().items()})

    def update(self, rollout, progress):
        """One gradient step on a rollout of n slots (see ``RolloutWorker.collect``) at the training progress z."""
        training, guidance = self.settings.training, self.settings.guidance
        attenuation = prior_attenuation(guidance, progress)
        self.network.prior_scale = attenuation
        for group in self.optimizer.param_groups:
            group["lr"] = linear_schedule(training.learning_rate, progress)

        logits, value, last_value = self._replay(rollout)
        observation = rollout["observation"][:-1]
        self.exploration.fit(observation)

        action, behavior_log_probability, reward = (
            rollout[key].transpose(1, 2) for key in ("action", "log_probability", "reward"))
        log_policy = torch.log_softmax(logits, dim=-1)
        log_probability = log_policy.gather(-1, action[..., None]).squeeze(-1)
        with torch.no_grad():
            discount = training.discount * (1.0 - rollout["done"].float())
            target, advantage = v_trace(log_probability - behavior_log_probability, discount[:, None],
                                        training.reward_scale * reward, value, last_value)
        entropy = -(log_policy * torch.softmax(logits, dim=-1)).sum(dim=-1)

        # Means over the slots and missions of the rollout, summed over the UAVs
        loss = (0.5 * (target - value).pow(2).mean(dim=(0, 2)).sum()
                + (-log_probability * advantage).mean(dim=(0, 2)).sum()
                - entropy.mean(dim=(0, 2)).sum() * linear_schedule(training.entropy_weight, progress))
        if guidance.enabled and attenuation > 0:
            prior = observation[..., -self.network.num_actions:].transpose(1, 2)
            feasible = rollout["feasible"][:-1].transpose(1, 2)
            loss = loss + attenuation * guidance.loss_weight * guidance_loss(
                prior, feasible, log_policy, guidance.loss_temperature, guidance.loss_gate)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), training.max_grad_norm)
        self.optimizer.step()

    def _replay(self, rollout):
        """Masked logits (n, U, batch, |A|) and values (n, U, batch) of the current policy on the rollout."""
        memory, logits, values = rollout["memory"], [], []
        for t, done in enumerate(rollout["done"]):
            slot_logits, slot_values, memory = self.network(rollout["observation"][t], memory)
            logits.append(mask_logits(slot_logits, rollout["feasible"][t]))
            values.append(slot_values)
            memory = reset_memory(memory, done)
        with torch.no_grad():
            _, last_value, _ = self.network(rollout["observation"][-1], memory)
        return torch.stack(logits), torch.stack(values), last_value


def reset_memory(memory, done):
    """Clear the memory (U, layers + 1, L, batch, width) of the missions that have ended."""
    return memory.masked_fill(done[:, None], 0.0)
