"""Semantic profile and onboard guidance encoder.

A large language model writes the semantic profile g^Q once per mission. In every slot, the encoder maps the
profile and the observed PoI features of a UAV to the guidance vector

    z = [offset to the target (2), threshold urgency of the target, backlog of the target, action prior (|A|)].
"""
import json
import math
from pathlib import Path

import numpy as np

from .settings import ROOT

PROFILE_KEYS = (
    "urgency_weight",           # alpha_A
    "over_threshold_weight",    # alpha_Gamma
    "backlog_weight",           # alpha_Q
    "distance_weight",          # alpha_d
    "collect_weight",           # alpha_c
    "energy_distance_weight",   # alpha_E
)
PROFILE_MIN, PROFILE_MAX = 0.1, 5.0     # alpha_min, alpha_max

HOVER_PENALTY = 0.05            # lambda_h
COLLECT_URGENCY = 0.65          # lambda_A^b
COLLECT_BACKLOG = 0.35          # lambda_Q^b
MOVE_PENALTY = 0.18             # lambda_m
LOW_ENERGY_PENALTY = 1.0        # lambda_E^b
LOW_ENERGY_THRESHOLD = 0.25     # E_th
NAVIGATION_BASE = 0.35          # varphi_0
NAVIGATION_URGENCY = 0.65       # varphi_1
MIN_PRIOR_SCALE = 0.15          # b_min

# Columns of the PoI features of an observation
REL_X, REL_Y, DISTANCE, BACKLOG, AGE, MARGIN, URGENCY, VIOLATED, IN_RANGE = range(9)


def validate_profile(profile):
    """Validator: reject incomplete, non-numeric, and out-of-bound profiles."""
    checked = {}
    for key in PROFILE_KEYS:
        if key not in profile:
            raise ValueError("the profile lacks %s" % key)
        value = profile[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("%s = %r is not a number" % (key, value))
        if not PROFILE_MIN <= value <= PROFILE_MAX:
            raise ValueError("%s = %g is outside [%g, %g]" % (key, value, PROFILE_MIN, PROFILE_MAX))
        checked[key] = float(value)
    return checked


def load_profile(path, name="default"):
    path = Path(path)
    profiles = json.loads((path if path.is_absolute() else ROOT / path).read_text())["profiles"]
    return validate_profile(profiles[name])


class GuidanceEncoder:
    """Deterministic encoder of the guidance vector z^Q, computed from the observation of one UAV."""

    def __init__(self, profile, region_size, displacements):
        self.profile = validate_profile(profile)
        size = np.asarray(region_size, dtype=np.float64)
        # Displacements a normalized by the field size, v_a
        self.moves = (np.asarray(displacements, dtype=np.float32) / size).astype(np.float32)
        self.lengths = [float(np.linalg.norm(move)) for move in self.moves]
        self.dimension = 4 + len(self.moves)

    def encode(self, features, poi_ids, energy_ratio, feasible, uav):
        """Guidance vector of UAV ``uav`` (counted from 0) for its nearest PoIs (one row of features each)."""
        target = features[self._assign_target(features, poi_ids, energy_ratio, uav)]
        guidance = np.empty(self.dimension, dtype=np.float32)
        guidance[:4] = target[[REL_X, REL_Y, URGENCY, BACKLOG]]
        guidance[4:] = self._action_prior(target, energy_ratio, feasible)
        return np.clip(guidance, -1.0, 1.0)

    def _assign_target(self, features, poi_ids, energy_ratio, uav):
        """Rank the observed PoIs by their priority score S and apply the cyclic rank shift of the UAV."""
        weight = self.profile
        distance_weight = weight["distance_weight"] + weight["energy_distance_weight"] * (1.0 - energy_ratio)
        score = (weight["urgency_weight"] * features[:, URGENCY]
                 + weight["over_threshold_weight"] * features[:, VIOLATED]
                 + weight["backlog_weight"] * features[:, BACKLOG]
                 + weight["collect_weight"] * features[:, IN_RANGE]
                 - distance_weight * features[:, DISTANCE])
        ranking = np.lexsort((poi_ids, -score))
        return ranking[uav % len(ranking)]

    def _action_prior(self, target, energy_ratio, feasible):
        """Action prior b, scaled to at most 1 in magnitude on the feasible displacements."""
        urgency, backlog, violated = float(target[URGENCY]), float(target[BACKLOG]), float(target[VIOLATED])
        offset = target[[REL_X, REL_Y]].astype(np.float32)
        offset_length = float(np.linalg.norm(offset))
        need = min(max(urgency, backlog, violated, 0.0), 1.0)
        prior = np.zeros(len(self.moves), dtype=np.float32)
        if target[IN_RANGE] > 0.0:
            # The target is in collection range: prefer hovering.
            desire = min(max(COLLECT_URGENCY * urgency + COLLECT_BACKLOG * backlog, 0.0), 1.0)
            if violated > 0.0:
                desire = max(desire, need)
            for a, length in enumerate(self.lengths):
                hover = length <= 1e-8
                prior[a] = self.profile["collect_weight"] * desire if hover else -MOVE_PENALTY * length
        else:
            # The target is out of range: prefer displacements that approach it.
            energy_penalty = LOW_ENERGY_PENALTY * max(LOW_ENERGY_THRESHOLD - energy_ratio, 0.0)
            scale = NAVIGATION_BASE + NAVIGATION_URGENCY * need
            for a, (move, length) in enumerate(zip(self.moves, self.lengths)):
                if offset_length <= 1e-8:
                    alignment = 0.0
                elif length <= 1e-8:
                    alignment = -HOVER_PENALTY
                else:
                    alignment = float(np.dot(move, offset)) / (length * offset_length)
                approach = offset_length - float(np.linalg.norm(offset - move))
                prior[a] = alignment + self.profile["distance_weight"] * approach
                prior[a] = float(prior[a]) - energy_penalty * length
                prior[a] = float(prior[a]) * scale
        largest = float(np.max(np.abs(prior[feasible]))) if feasible.any() else 0.0
        if largest <= 1e-8:
            return np.zeros_like(prior)
        return np.where(feasible, prior * np.float32(max(need, MIN_PRIOR_SCALE) / largest), np.float32(0.0))
