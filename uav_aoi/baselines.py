"""Reference schemes without reinforcement learning: ES-Priority, Cluster-RR, Max-AoI, BD-Greedy, and Random.

Max-AoI, BD-Greedy, and Cluster-RR select their targets among all PoIs and hover once the target is in collection
range. Otherwise they take the feasible displacement that minimizes the remaining distance, and they follow the
shortest feasible detour when a no-fly zone blocks the way. ES-Priority and Random sample their displacements.
"""
import heapq
import math

import numpy as np

from .environment import SPLITS, CrowdsensingEnvironment, mean_metrics
from .guidance import AGE, BACKLOG, IN_RANGE, load_profile

INVERSE_TEMPERATURE = 8.0       # of ES-Priority, scaled by the urgency and the backlog of the target
SAMPLING_REPETITIONS = 10       # missions per arrival sequence of the sampling schemes
MAX_EXPANSIONS = 60000


class DetourPlanner:
    """Moves a UAV toward a PoI, around the no-fly zones if necessary."""

    detours = {}    # known detours of all missions: (region, range, displacements) -> {(PoI, position): path}

    def __init__(self, environment):
        s = environment.settings
        self.environment = environment
        self.lengths = np.linalg.norm(environment.displacements, axis=1)
        self.radius = math.sqrt(s.collection_radius ** 2 - s.uav_altitude ** 2) / s.grid_scale
        self.paths = self.detours.setdefault((s.region, self.radius, tuple(self.lengths)), {})
        self.plans = {}     # UAV -> [PoI, remaining displacements, expected position]

    def hover(self, u):
        self.plans.pop(u, None)
        return 0

    def approach(self, u, p):
        """Next displacement of UAV u toward PoI p, which is out of collection range."""
        position = self.environment.uav_position[u].copy()
        plan = self.plans.get(u)
        if plan is None or plan[0] != p or not plan[1] or np.abs(plan[2] - position).max() > 1e-6:
            self.plans.pop(u, None)
            action = self._straight(u, p)
            if action != 0:
                return action
            path = self._detour(p, position)
            if not path:
                return 0
            plan = self.plans[u] = [p, list(path), position]
        action = plan[1].pop(0)
        plan[2] = position + self.environment.displacements[action]
        return action

    def _straight(self, u, p):
        """Feasible displacement with the smallest remaining distance, the shorter one in a tie."""
        e = self.environment
        feasible = np.flatnonzero(e.feasible[u])
        remaining = [float(np.linalg.norm(e.poi_position[p] - (e.uav_position[u] + e.displacements[a]))) for a in feasible]
        return int(min(zip(remaining, self.lengths[feasible], feasible))[2])

    def _detour(self, p, start):
        """Shortest feasible displacement sequence (A*) from ``start`` into the collection range of PoI p."""
        key = (p, round(float(start[0]), 4), round(float(start[1]), 4))
        if key not in self.paths:
            self.paths[key] = self._search(self.environment.poi_position[p], start, key[1:])
        return self.paths[key]

    def _search(self, target, start, start_key):
        longest = float(self.lengths.max())

        def slots_left(q):
            distance = max(0.0, math.hypot(q[0] - target[0], q[1] - target[1]) - self.radius)
            return math.ceil(distance / longest - 1e-9)

        count = 0
        heap = [(slots_left(start), 0.0, count, 0, (float(start[0]), float(start[1])), ())]
        best = {start_key: (0, 0.0)}
        while heap and count < MAX_EXPANSIONS:
            _, flown, _, slots, q, actions = heapq.heappop(heap)
            if math.hypot(q[0] - target[0], q[1] - target[1]) < self.radius - 1e-9:
                return list(actions)
            if best.get((round(q[0], 4), round(q[1], 4)), (1e9, 0)) < (slots, flown):
                continue
            for a in np.flatnonzero(self.environment.airspace.feasible(q)):
                if a == 0:
                    continue
                r = (q[0] + self.environment.displacements[a, 0], q[1] + self.environment.displacements[a, 1])
                key, cost = (round(r[0], 4), round(r[1], 4)), (slots + 1, flown + self.lengths[a])
                if key in best and best[key] <= cost:
                    continue
                best[key] = cost
                count += 1
                heapq.heappush(heap, (slots + 1 + slots_left(r), cost[1], count, slots + 1, r, actions + (int(a),)))
        return None


class RankingScheme:
    """UAV u moves toward the PoI at rank 1 + ((u - 1) mod P) of the scores of all PoIs."""

    def __init__(self, environment):
        self.environment = environment
        self.planner = DetourPlanner(environment)

    def score(self, u, features):
        raise NotImplementedError

    def act(self, observation):
        actions = []
        for u in range(self.environment.settings.num_uavs):
            features = self.environment.poi_features(u)
            ranking = np.lexsort((np.arange(len(features)), -self.score(u, features)))
            p = int(ranking[u % len(ranking)])
            in_range = features[p, IN_RANGE] > 0
            actions.append(self.planner.hover(u) if in_range else self.planner.approach(u, p))
        return actions


class MaxAoI(RankingScheme):
    """The PoI with the largest service age."""

    def score(self, u, features):
        return features[:, AGE]


class BacklogDistanceGreedy(RankingScheme):
    """The PoI with the largest ratio of queue backlog to distance."""

    def score(self, u, features):
        distance = self.environment.distances(self.environment.uav_position[u])
        return features[:, BACKLOG] * float(self.environment.settings.num_slots) / distance


class ClusterRoundRobin:
    """K-means partition of the PoIs into one cluster per UAV, visited in a fixed nearest-neighbor tour."""

    def __init__(self, environment):
        self.environment = environment
        self.planner = DetourPlanner(environment)
        points, start = environment.poi_position, environment.uav_position
        num_uavs = environment.settings.num_uavs
        labels, centers = kmeans(points, num_uavs)
        # The clusters are assigned in the order of the angle of their centers around the start point.
        order = np.argsort(np.arctan2(centers[:, 1] - start[0, 1], centers[:, 0] - start[0, 0]))
        self.tours = [nearest_neighbor_tour(points, np.flatnonzero(labels == order[u]), start[u]) for u in range(num_uavs)]
        self.visits = [0] * num_uavs

    def act(self, observation):
        actions = []
        for u, tour in enumerate(self.tours):
            if not tour:
                actions.append(0)
                continue
            p = tour[self.visits[u] % len(tour)]
            if self.environment.poi_features(u, np.array([p]))[0, IN_RANGE] > 0:
                self.visits[u] += 1
                actions.append(0)
            else:
                actions.append(self.planner.approach(u, p))
        return actions


def kmeans(points, k, iterations=100):
    """Lloyd iterations from a farthest-point initialization."""
    centers = [points[np.argmin(points[:, 0] + points[:, 1])]]
    while len(centers) < k:
        distance = np.linalg.norm(points[:, None, :] - np.asarray(centers)[None], axis=2).min(axis=1)
        centers.append(points[int(np.argmax(distance))])
    centers = np.asarray(centers)
    for _ in range(iterations):
        labels = np.argmin(np.linalg.norm(points[:, None, :] - centers[None], axis=2), axis=1)
        updated = np.asarray([points[labels == j].mean(axis=0) if np.any(labels == j) else centers[j] for j in range(k)])
        if np.allclose(updated, centers):
            break
        centers = updated
    return labels, centers


def nearest_neighbor_tour(points, members, position):
    members, tour = list(members), []
    while members:
        p = min(members, key=lambda m: (np.linalg.norm(points[m] - position), m))
        members.remove(p)
        tour.append(int(p))
        position = points[p]
    return tour


class RandomMovement:
    """A uniformly drawn feasible displacement."""

    def __init__(self, environment, rng):
        self.rng = rng

    def act(self, observation):
        return [int(self.rng.choice(np.flatnonzero(feasible))) for feasible in observation["feasible"]]


class ESPriority:
    """Softmax sampling from the action prior of a profile whose weights were found by a search in simulation."""

    def __init__(self, environment, rng):
        self.size, self.rng = environment.guidance_size, rng

    def act(self, observation):
        actions = []
        for local, feasible in zip(observation["observation"], observation["feasible"]):
            guidance = local[-self.size:].astype(np.float64)
            allowed = np.flatnonzero(feasible)
            urgency, backlog = np.clip(guidance[2], 0, 1), np.clip(guidance[3], 0, 1)
            strength = float(np.clip(0.35 + 0.65 * (0.7 * urgency + 0.3 * backlog), 0, 1))
            logits = INVERSE_TEMPERATURE * strength * guidance[4:][allowed]
            weights = np.exp(logits - logits.max())
            actions.append(int(self.rng.choice(allowed, p=weights / weights.sum())))
        return actions


SCHEMES = {
    "es_priority": ESPriority,
    "cluster_rr": ClusterRoundRobin,
    "max_aoi": MaxAoI,
    "bd_greedy": BacklogDistanceGreedy,
    "random": RandomMovement,
}
SAMPLING_SCHEMES = ("es_priority", "random")


def run_baseline(scheme, settings, split="test", sequence=0, stream=0, profile=None):
    """Metrics of one mission.

    ``stream`` is the seed of the sampling schemes. ``profile`` replaces the optimized profile of ES-Priority.
    """
    if scheme == "es_priority":
        profile = profile or load_profile("profiles/reference_profiles.json", "optimized")
    else:
        profile = None
    environment = CrowdsensingEnvironment(settings, profile, split, sequence)
    if scheme in SAMPLING_SCHEMES:
        controller = SCHEMES[scheme](environment, np.random.default_rng(stream))
    else:
        controller = SCHEMES[scheme](environment)
    observation, done = environment.observe(), False
    while not done:
        observation, _, done, metrics = environment.step(controller.act(observation))
    return metrics


def evaluate_baseline(scheme, settings):
    """Mean metrics on the test sequences, over several repetitions for the sampling schemes."""
    repetitions = SAMPLING_REPETITIONS if scheme in SAMPLING_SCHEMES else 1
    results = [run_baseline(scheme, settings, sequence=i, stream=1000 + i + 100000 * r)
               for r in range(repetitions) for i in range(SPLITS["test"][1])]
    return mean_metrics(results)
