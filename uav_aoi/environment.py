"""Slot-level simulation of multi-UAV crowdsensing with packet-level age of information (AoI).

Each slot consists of the packet arrivals at the PoIs, the displacements of the UAVs, and the first-in first-out
(FIFO) data collection. The generation times of the packets drive the AoI integral and the performance metrics,
whereas the observations of the UAVs contain only the service age and the backlog of the PoIs.
"""
import math

import numpy as np

from .guidance import GuidanceEncoder
from .regions import REGIONS, load_pois, start_positions

METRICS = ("kappa", "omega", "chi", "zeta", "xi")

# Air-to-ground channel
PATH_LOSS_OFFSET = 54.05        # C_0 (dB)
LOS_GAIN = 19.9                 # C_Delta (dB)
PATH_LOSS_EXPONENT = 2          # eta_L
LOS_ALPHA, LOS_BETA = 4.88, 0.43
TRANSMIT_POWER = 20             # P_tx (dBm)
NOISE_POWER = -104              # P_noise (dBm)

# Rotary-wing propulsion
BLADE_POWER = 58.06             # P_0 (W)
INDUCED_POWER = 79.76           # P_i (W)
TIP_SPEED = 120                 # U_tip (m/s)
INDUCED_VELOCITY = 4.03         # v_0 (m/s)
DRAG_RATIO, AIR_DENSITY, ROTOR_SOLIDITY, ROTOR_AREA = 0.2, 1.225, 0.05, 0.503

REFERENCE_GENERATION_TIME = -1.0    # sigma_p^0 (s)
VIOLATION_PENALTY = 24000.0         # epsilon_kappa = VIOLATION_PENALTY / P

# Arrival sequences: training draws a new one per mission, validation and test use fixed sets.
SPLITS = {"train": (0, None), "validation": (1, 8), "test": (2, 32)}


def displacement_table(short, longest):
    """Displacements in coordinate units: hovering, eight short moves, and four moves of maximum length."""
    diagonal = short / math.sqrt(2)
    return np.array([
        [0, 0],
        [-diagonal, diagonal], [0, short], [diagonal, diagonal], [-short, 0], [short, 0],
        [-diagonal, -diagonal], [0, -short], [diagonal, -diagonal],
        [0, longest], [0, -longest], [longest, 0], [-longest, 0],
    ])


def observation_size(settings, num_actions):
    """Length of the observation of one UAV: own state, neighbors, PoI features, and guidance vector."""
    return 2 + 5 * (settings.num_uavs - 1) + 9 * settings.num_observed_pois + 4 + num_actions


def forward_flight_power(v):
    """Propulsion power P_f(v) of steady forward flight (W)."""
    return (BLADE_POWER * (1 + 3 * v ** 2 / TIP_SPEED ** 2)
            + INDUCED_POWER * np.sqrt(np.sqrt(1 + v ** 4 / (4 * INDUCED_VELOCITY ** 4)) - v ** 2 / (2 * INDUCED_VELOCITY ** 2))
            + 0.5 * DRAG_RATIO * AIR_DENSITY * ROTOR_SOLIDITY * ROTOR_AREA * v ** 3)


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (b[..., 0] - o[..., 0]) * (a[..., 1] - o[..., 1])


class Airspace:
    """Displacement feasibility: the straight path stays inside the field and crosses no no-fly zone."""

    def __init__(self, size, no_fly_zones, displacements):
        self.size = np.asarray(size, dtype=np.float64)
        self.displacements = np.asarray(displacements, dtype=np.float64)
        zones = np.asarray(no_fly_zones, dtype=np.float64)
        self.edge_start = zones.reshape(1, -1, 2)
        self.edge_end = np.roll(zones, -1, axis=1).reshape(1, -1, 2)

    def feasible(self, position):
        """Mask F over the displacements from a position."""
        start = np.asarray(position, dtype=np.float64)
        end = start + self.displacements
        inside = ((end >= 0) & (end <= self.size)).all(axis=1)
        p, q = np.broadcast_to(start, end.shape)[:, None, :], end[:, None, :]
        a, b = self.edge_start, self.edge_end
        boxes_overlap = ((np.maximum(p, q) >= np.minimum(a, b)) & (np.maximum(a, b) >= np.minimum(p, q))).all(axis=-1)
        crossing = (boxes_overlap & (_cross(p, q, a) * _cross(p, q, b) <= 0) & (_cross(a, b, p) * _cross(a, b, q) <= 0))
        return inside & ~crossing.any(axis=1)


class CrowdsensingEnvironment:
    """Fleet of U UAVs that collects sensing packets from P PoIs over a mission of T slots.

    ``settings`` are the environment settings and ``profile`` is the semantic profile. Without a profile the
    guidance part of the observation is zero. The validation and test splits hold fixed arrival sequences, and
    ``seed`` modulo their number selects the sequence.
    """

    def __init__(self, settings, profile=None, split="train", seed=0):
        self.settings = s = settings
        self.region = REGIONS[s.region]
        pois = load_pois(s.region)
        self.poi_position = pois.positions
        self.poi_weight = pois.weights
        self.normalized_weight = pois.weights / np.mean(pois.weights)
        self.arrival_rate = pois.arrival_rates
        self.num_pois = len(pois.weights)
        self.size = np.asarray(self.region.size, dtype=np.float64)
        self.horizon = s.num_slots * s.slot_duration            # X = T tau
        self.threshold = s.aoi_threshold * s.slot_duration      # Gamma tau

        self.displacements = displacement_table(s.short_displacement, s.slot_duration * s.uav_speed / s.grid_scale)
        self.num_actions = len(self.displacements)
        travel_time = np.sqrt(np.sum(np.square(self.displacements * s.grid_scale), axis=1)) / s.uav_speed
        self.collection_time = np.maximum(0.0, s.slot_duration - travel_time)
        hover_power = BLADE_POWER + INDUCED_POWER
        self.slot_energy = (forward_flight_power(s.uav_speed) * travel_time
                            + hover_power * (s.slot_duration - travel_time))
        if s.uav_energy < s.num_slots * self.slot_energy.max():
            raise ValueError("the energy budget does not cover the mission, E_max < T e_max")
        self.airspace = Airspace(self.region.size, self.region.no_fly_zones, self.displacements)

        self.encoder = GuidanceEncoder(profile, self.region.size, self.displacements) if profile else None
        self.guidance_size = 4 + self.num_actions
        self.observation_size = observation_size(s, self.num_actions)

        self.split_code, self.num_sequences = SPLITS[split]
        self.sequence = None if self.num_sequences is None else seed % self.num_sequences
        self.arrival_rng = np.random.default_rng(np.random.SeedSequence([SPLITS["train"][0], seed]))
        self.reset()

    # ------------------------------------------------------------------ mission

    def reset(self):
        """Start a new mission and return the first observation."""
        s = self.settings
        self.slot = 0       # number of completed slots
        self.uav_position = start_positions(s.region, s.num_uavs)
        self.uav_energy = np.full(s.num_uavs, float(s.uav_energy))
        self.energy_use = [[] for _ in range(s.num_uavs)]
        self.queues = [[] for _ in range(self.num_pois)]            # generation times of the waiting packets
        self.backlog = np.zeros(self.num_pois, dtype=np.int64)
        self.last_completion = np.zeros(self.num_pois)              # c_p
        self.freshest = np.full(self.num_pois, REFERENCE_GENERATION_TIME)       # m_p(x)
        self.last_served = np.full(self.num_pois, REFERENCE_GENERATION_TIME)    # sigma_{p,j-1} of the next packet
        self.age_integral = np.zeros(self.num_pois)                 # integral of the packet-level AoI up to age_time
        self.age_time = np.zeros(self.num_pois)
        self.deliveries = [[] for _ in range(self.num_pois)]        # (completion, generation) pairs of the slot
        self.violations = np.zeros(self.num_pois)
        self.violation_ratio = [0]
        self.packets_arrived = 0
        self.packets_delivered = 0
        self.previous_age_cost = None
        self.arrivals = self._draw_arrivals()
        self._arrive()
        self._update_feasible()
        return self.observe()

    def step(self, actions):
        """Execute one slot for the displacement indices of all UAVs.

        Returns the next observation, the shaped credit of every UAV, whether the mission has ended, and the
        metrics of the mission (None before its end).
        """
        s = self.settings
        credit = np.zeros(s.num_uavs)
        for u, action in enumerate(actions):
            if not self.feasible[u, action]:
                raise ValueError("displacement %d of UAV %d is infeasible" % (action, u + 1))
            self.uav_position[u] += self.displacements[action]
            self.energy_use[u].append(self.slot_energy[action])
            self.uav_energy[u] -= self.slot_energy[action]
            credit[u] = s.reward_collection * self._collect(u, self.collection_time[action])
        self._register_deliveries()
        self.slot += 1
        done = self.slot >= s.num_slots
        if not done:
            self._arrive()

        age = self.slot * s.slot_duration - self.last_completion    # A_p[t+1]
        violated = age > self.threshold
        self.violations += violated
        self.violation_ratio.append(np.count_nonzero(violated) / self.num_pois)
        age_cost = (s.reward_age * np.mean(self.normalized_weight * np.minimum(age / self.threshold, 1.0))
                    + s.reward_violation * np.mean(self.normalized_weight * violated))
        difference = 0.0
        if self.previous_age_cost is not None:
            difference = s.reward_difference * np.clip(age_cost - self.previous_age_cost, -1.0, 1.0)
        self.previous_age_cost = age_cost
        credit -= age_cost + difference
        credit -= s.reward_violation_count * self.violation_ratio[-1]

        self._update_feasible()
        return self.observe(), credit, done, self._metrics() if done else None

    # ------------------------------------------------------------------ packets

    def _draw_arrivals(self):
        """Bernoulli arrivals of all PoIs (rows) and slots (columns) of one mission."""
        rng = self.arrival_rng
        if self.sequence is not None:
            rng = np.random.default_rng(np.random.SeedSequence([self.split_code, self.sequence]))
        return rng.random((self.num_pois, self.settings.num_slots)) < self.arrival_rate[:, None]

    def _arrive(self):
        """Packets that arrive at the beginning of a slot carry its start time as generation time."""
        for p in np.flatnonzero(self.arrivals[:, self.slot]):
            self.queues[p].append(self.slot * self.settings.slot_duration)
            self.backlog[p] += 1
            self.packets_arrived += 1

    def distances(self, position):
        """Three-dimensional distances (m) between a UAV at ``position`` and all PoIs."""
        s = self.settings
        offset = self.poi_position * s.grid_scale - position * s.grid_scale
        return np.sqrt(offset[:, 0] * offset[:, 0] + offset[:, 1] * offset[:, 1] + s.uav_altitude * s.uav_altitude)

    def _rate(self, position, p, distance):
        """Collection rate R (Mb/s) of the link between a UAV at ``position`` and PoI p."""
        s = self.settings
        dx = position[0] * s.grid_scale - self.poi_position[p, 0] * s.grid_scale
        dy = position[1] * s.grid_scale - self.poi_position[p, 1] * s.grid_scale
        elevation = math.degrees(math.atan2(s.uav_altitude, math.sqrt(dx * dx + dy * dy)))
        path_loss = (PATH_LOSS_OFFSET + 10 * PATH_LOSS_EXPONENT * math.log10(distance)
                     - LOS_GAIN / (1 + LOS_ALPHA * math.exp(-LOS_BETA * (elevation - LOS_ALPHA))))
        snr = math.pow(10, (TRANSMIT_POWER - path_loss - NOISE_POWER) / 10)
        return s.bandwidth * 1e6 * math.log2(1 + snr) / 1e6

    def _collect(self, u, duration):
        """FIFO data collection of UAV u, returns the weighted generation-time increments of its packets."""
        s = self.settings
        if duration <= 0:
            return 0.0
        position = self.uav_position[u]
        distance = self.distances(position)
        reachable = np.flatnonzero((distance < s.collection_radius) & (self.backlog > 0))
        candidates = []
        for p in reachable[np.argsort(distance[reachable], kind="stable")]:
            rate = self._rate(position, p, distance[p])
            if rate >= s.min_rate:
                candidates.append((p, rate))
        time = (self.slot + 1) * s.slot_duration - duration
        remaining = duration
        increments = []
        for p, rate in candidates[:s.max_served_pois]:
            queue = self.queues[p]
            packet_time = s.packet_size / rate
            served = min(s.max_packets_per_poi, len(queue), int(math.floor(remaining * rate / s.packet_size + 1e-9)))
            for k in range(1, served + 1):
                generation = queue.pop(0)
                increments.append((generation - self.last_served[p]) * self.poi_weight[p])
                self.last_served[p] = generation
                self.deliveries[p].append((time + k * packet_time, generation))
            self.backlog[p] -= served
            self.packets_delivered += served
            time += served * packet_time
            remaining -= served * packet_time
        return sum(increments)

    def _register_deliveries(self):
        """Update the ages of the PoIs with the deliveries of the slot in the order of their completion."""
        for p, deliveries in enumerate(self.deliveries):
            for completion, generation in sorted(deliveries):
                self._integrate_age(p, completion)
                self.freshest[p] = max(self.freshest[p], generation)
                self.last_completion[p] = max(self.last_completion[p], completion)
            deliveries.clear()

    def _integrate_age(self, p, time):
        """Extend the integral of the packet-level AoI x - m_p(x) of PoI p up to ``time``."""
        start = self.age_time[p]
        if time > start:
            self.age_integral[p] += (time - start) * (0.5 * (time + start) - self.freshest[p])
            self.age_time[p] = time

    # ------------------------------------------------------------------ observations

    def _update_feasible(self):
        self.feasible = np.stack([self.airspace.feasible(position) for position in self.uav_position])

    def poi_features(self, u, pois=None):
        """Features of the given PoIs (all if None) as seen by UAV u, one row per PoI in the order of the paper."""
        s = self.settings
        pois = np.arange(self.num_pois) if pois is None else pois
        offset = (self.poi_position[pois] - self.uav_position[u]) / self.size
        age = self.slot * s.slot_duration - self.last_completion[pois]
        return np.column_stack([
            offset,
            np.minimum(np.sqrt(offset[:, 0] * offset[:, 0] + offset[:, 1] * offset[:, 1]), 1.0),
            np.minimum(self.backlog[pois] / float(s.num_slots), 1.0),
            np.minimum(age / self.horizon, 1.0),
            np.maximum(0.0, self.threshold - age) / self.threshold,
            np.minimum(age / self.threshold, 1.0),
            age > self.threshold,
            self.distances(self.uav_position[u])[pois] < s.collection_radius,
        ])

    def nearest_pois(self, u):
        """The K nearest PoIs of UAV u, ties broken by the smaller index."""
        distance = self.distances(self.uav_position[u])
        return np.argsort(distance, kind="stable")[:self.settings.num_observed_pois]

    def _neighbor_features(self, u):
        """Visibility, offset, distance, and residual energy of the other UAVs, zero if out of sight."""
        s = self.settings
        rows = []
        for i in range(s.num_uavs):
            if i == u:
                continue
            dx, dy = self.uav_position[u] * s.grid_scale - self.uav_position[i] * s.grid_scale
            if math.sqrt(dx * dx + dy * dy + s.uav_altitude * s.uav_altitude) < s.uav_visibility:
                x, y = (self.uav_position[i] - self.uav_position[u]) / self.size
                rows += [1.0, x, y, min(math.sqrt(x * x + y * y), 1.0), self.uav_energy[i] / s.uav_energy]
            else:
                rows += [0.0] * 5
        return rows

    def observe(self):
        """Local observations of all UAVs (including the guidance vector) and their feasible displacements."""
        s = self.settings
        observation = np.zeros((s.num_uavs, self.observation_size), dtype=np.float32)
        neighbors_end = 2 + 5 * (s.num_uavs - 1)
        for u in range(s.num_uavs):
            energy_ratio = self.uav_energy[u] / s.uav_energy
            pois = self.nearest_pois(u)
            features = self.poi_features(u, pois)
            observation[u, :2] = energy_ratio, self.slot / s.num_slots
            observation[u, 2:neighbors_end] = self._neighbor_features(u)
            observation[u, neighbors_end:-self.guidance_size] = features.ravel()
            if self.encoder is not None:
                observation[u, -self.guidance_size:] = self.encoder.encode(
                    features, pois, energy_ratio, self.feasible[u], u)
        return {"observation": observation, "feasible": self.feasible.copy()}

    # ------------------------------------------------------------------ metrics

    def _metrics(self):
        """Threshold-AoI cost, weighted AoI, violation ratio, collection ratio, and propulsion-energy ratio."""
        s = self.settings
        for p in range(self.num_pois):
            self._integrate_age(p, self.horizon)
        normalizer = self.num_pois * self.horizon * s.slot_duration
        energy = np.sum([np.sum(use) for use in self.energy_use])
        return {
            "kappa": float(np.sum(self._threshold_cost() * self.normalized_weight) / normalizer),
            "omega": float(np.sum(self.age_integral * self.normalized_weight) / normalizer),
            "chi": float(np.sum(self.violation_ratio) / s.num_slots),
            "zeta": self.packets_delivered / self.packets_arrived if self.packets_arrived else 0.0,
            "xi": float(energy / (s.num_uavs * s.uav_energy)),
        }

    def _threshold_cost(self):
        """Integral of the packet-level AoI plus the penalty of the slots above the threshold, for every PoI."""
        slot_duration = self.settings.slot_duration
        penalty = VIOLATION_PENALTY * slot_duration / self.num_pois
        return self.age_integral + self.violations * slot_duration * penalty

    def poi_summary(self):
        """State of the PoIs after the mission: threshold-AoI cost, violation ratio, and two masks.

        The masks mark the PoIs with at least one delivered packet and those above the threshold at the end.
        The mean of the costs is the cost of the mission.
        """
        s = self.settings
        return {
            "kappa": self._threshold_cost() * self.normalized_weight / (self.horizon * s.slot_duration),
            "chi": self.violations / s.num_slots,
            "collected": self.last_served > REFERENCE_GENERATION_TIME,
            "over_threshold": self.horizon - self.last_completion > self.threshold,
        }


def mean_metrics(results):
    """Mean of the metrics of several missions."""
    return {key: float(np.mean([r[key] for r in results])) for key in METRICS}
