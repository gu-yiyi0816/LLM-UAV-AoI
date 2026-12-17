"""Distributed training: the workers collect rollouts in parallel and the learner updates the policy.

The policy with the lowest threshold-AoI cost on the validation sequences is kept.
"""
import csv
import queue
import threading
import time
from pathlib import Path

import ray
import torch

from .environment import METRICS, SPLITS, mean_metrics
from .exploration import ExplorationNetworks, GeometryNovelty
from .learner import Learner, reset_memory
from .network import mask_logits, sample_movements
from .policies import MissionBatch, build_network, run_missions, save_policy
from .settings import linear_schedule, prior_attenuation


class RolloutWorker:
    """Runs several missions with the latest policy and returns rollouts of n slots."""

    def __init__(self, settings, rank):
        self.settings = settings
        environment, training = settings.environment, settings.training
        seed = training.seed + training.envs_per_worker * rank
        torch.manual_seed(seed)
        self.missions = MissionBatch(settings, "train", seed, training.envs_per_worker)
        self.network = build_network(settings).train()
        self.exploration = ExplorationNetworks(self.network.observation_size, environment.num_uavs)
        self.novelty = GeometryNovelty(environment.region, environment.num_uavs)
        self.state = self.missions.reset()
        self.memory = self.network.initial_memory(training.envs_per_worker)
        self.exploration_weight = 0.0

    def set_parameters(self, parameters, progress):
        network, exploration = parameters
        self.network.load_state_dict(network)
        self.exploration.load_state_dict(exploration)
        self.network.prior_scale = prior_attenuation(self.settings.guidance, progress)
        self.exploration_weight = linear_schedule(self.settings.training.exploration_weight, progress)

    @torch.no_grad()
    def collect(self):
        """Rollout of n slots with B missions.

        observation (n + 1, B, U, size), feasible (n + 1, B, U, |A|), action, log_probability, and reward (n, B, U),
        done (n, B), and the memory (U, layers + 1, L, B, width) at the beginning of the rollout.
        """
        start, slots = self.memory, []
        for _ in range(self.settings.training.rollout_length):
            observation, feasible = self.state["observation"], self.state["feasible"]
            logits, _, self.memory = self.network(observation, self.memory)
            logits = mask_logits(logits, feasible)
            action = sample_movements(logits)
            log_policy = torch.log_softmax(logits, dim=-1).transpose(0, 1)
            log_probability = log_policy.gather(-1, action[..., None]).squeeze(-1)
            rnd, identity = self.exploration(observation)

            self.state, credit, done, _ = self.missions.step(action)
            intrinsic = (self.novelty(self.state["observation"]) + identity) * rnd
            slots.append({"observation": observation, "feasible": feasible, "action": action,
                          "log_probability": log_probability,
                          "reward": credit + intrinsic * self.exploration_weight, "done": done})
            if done.any():      # all missions have the same length
                self.memory = reset_memory(self.memory, done)
                self.novelty.restart(self.state["observation"])
        rollout = {key: [slot[key] for slot in slots] for key in slots[0]}
        for key, value in self.state.items():
            rollout[key].append(value)
        return {"memory": start, **{key: torch.stack(values) for key, values in rollout.items()}}


def join(rollouts):
    """Join rollouts along the dimension of the missions."""
    return {key: torch.cat([r[key] for r in rollouts], dim=3 if key == "memory" else 1) for key in rollouts[0]}


class RolloutQueue:
    """Keeps all workers busy and holds their finished rollouts until the learner takes them."""

    def __init__(self, workers, size):
        self.finished = queue.Queue(size)
        self.pending = {worker.collect.remote(): worker for worker in workers}
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.closed.is_set():
                ready, _ = ray.wait(list(self.pending), timeout=1.0)
                for reference in ready:
                    worker = self.pending.pop(reference)
                    self._put(ray.get(reference))
                    self.pending[worker.collect.remote()] = worker
        except Exception as error:      # for example a worker that ran out of memory
            self._put(error)

    def _put(self, item):
        while not self.closed.is_set():
            try:
                return self.finished.put(item, timeout=1.0)
            except queue.Full:
                pass

    def get(self, count):
        rollouts = []
        while len(rollouts) < count:
            item = self.finished.get()
            if isinstance(item, Exception):
                raise item
            rollouts.append(item)
        return rollouts

    def close(self):
        self.closed.set()
        self.thread.join()


def validate(learner, missions, seed):
    """Mean metrics of the current policy on the validation sequences. The random state of training is kept."""
    with torch.random.fork_rng():
        learner.network.eval()
        results = run_missions(learner.network, missions, seed)
        learner.network.train()
    return mean_metrics(results)


def train(settings, path):
    """Train a policy and write <path>.json (settings), <path>.csv (validation curve), and <path>.pt (best policy)."""
    training = settings.training
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    settings.save(path.with_suffix(".json"))
    cpus = training.num_workers * training.worker_cpus
    torch.set_num_threads(training.learner_cpus)
    ray.init(address="local", include_dashboard=False)
    try:
        if ray.cluster_resources().get("CPU", 0) < cpus:
            raise RuntimeError("the rollout workers need %d CPUs, see --workers and --worker-cpus" % cpus)
        learner = Learner(settings)
        worker_class = ray.remote(num_cpus=training.worker_cpus)(RolloutWorker)
        workers = [worker_class.remote(settings, rank) for rank in range(training.num_workers)]

        def distribute(progress):
            parameters = ray.put(learner.parameters())
            return [worker.set_parameters.remote(parameters, progress) for worker in workers]

        ray.get(distribute(0.0))
        missions = MissionBatch(settings, "validation", training.validation_seed, SPLITS["validation"][1])
        rollouts = RolloutQueue(workers, training.rollout_queue_size)
        step, next_validation, best, start = 0, training.validation_interval, float("inf"), time.time()
        with open(path.with_suffix(".csv"), "w", newline="") as file:
            log = csv.writer(file)
            log.writerow(["step", *METRICS])
            while step < training.total_steps:
                rollout = join(rollouts.get(training.rollouts_per_update))
                learner.update(rollout, step / training.total_steps)
                step += rollout["done"].numel()
                distribute(step / training.total_steps)
                if step >= next_validation:
                    next_validation += training.validation_interval
                    metrics = validate(learner, missions, training.validation_seed)
                    log.writerow([step, *metrics.values()])
                    file.flush()
                    print("step %d of %d, %.0f steps/s, validation cost kappa %.4f%s" % (
                        step, training.total_steps, step / (time.time() - start), metrics["kappa"],
                        " (best so far)" if metrics["kappa"] < best else ""), flush=True)
                    if metrics["kappa"] < best:
                        best = metrics["kappa"]
                        save_policy(path.with_suffix(".pt"), learner.network, settings, step)
        rollouts.close()
    finally:
        ray.shutdown()
