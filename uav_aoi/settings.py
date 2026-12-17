"""Parameters of the sensing environment, the semantic guidance, and the training procedure.

The default values are those of the parameter table of the paper. The comment behind a parameter gives its
symbol in the paper.
"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EnvironmentSettings:
    region: str = "beijing"
    num_uavs: int = 3                   # U
    aoi_threshold: float = 100.0        # Gamma (slots)
    packet_size: float = 1.0            # Delta (Mb)
    num_slots: int = 240                # T
    slot_duration: float = 20.0         # tau (s)
    grid_scale: float = 100.0           # varrho (m per coordinate unit)
    uav_speed: float = 20.0             # v (m/s)
    uav_altitude: float = 100.0         # H (m)
    uav_energy: float = 719280.0        # E_max (J)
    short_displacement: float = 1.5     # s (coordinate units)
    collection_radius: float = 500.0    # R_c (m)
    min_rate: float = 0.05              # R_min (Mb/s)
    bandwidth: float = 0.2              # B (MHz)
    max_served_pois: int = 10           # M
    max_packets_per_poi: int = 50       # N_max
    num_observed_pois: int = 16         # K
    uav_visibility: float = 500.0       # 3D form of the 490 m horizontal range at which UAVs observe each other (m)
    reward_collection: float = 1e-3     # lambda_col^r (1/s)
    reward_age: float = 0.25            # lambda_A^r
    reward_violation: float = 0.75      # lambda_Gamma^r
    reward_violation_count: float = 0.5  # lambda_em^r
    reward_difference: float = 0.2      # lambda_D^r


@dataclass
class GuidanceSettings:
    enabled: bool = True
    profile_file: str = "profiles/semantic_profiles.json"
    profile: str = "default"            # name of the semantic profile g^Q
    bias_weight: float = 6.0            # (beta_b, beta_rho, beta_Q) = bias_weight * (0.35, 0.455, 0.195)
    loss_weight: float = 0.08           # lambda_Q
    loss_temperature: float = 0.35      # tau_Q
    loss_gate: float = 0.03             # epsilon_Q
    anneal_start: float = 0.1           # z_delta, training progress at which delta(z) starts to decrease
    anneal_end: float = 0.4             # training progress at which delta(z) reaches its final value
    anneal_final: float = 0.0           # delta_min


@dataclass
class TrainingSettings:
    seed: int = 2026
    total_steps: int = 4_000_000        # environment steps
    num_workers: int = 4
    envs_per_worker: int = 4
    rollouts_per_update: int = 4
    rollout_queue_size: int = 8
    rollout_length: int = 20            # n, also the memory length L
    num_layers: int = 2                 # GTrXL layers
    gate_bias: float = 2.0
    discount: float = 0.99              # gamma
    reward_scale: float = 0.1
    max_grad_norm: float = 0.35
    # (initial value, final value, start and end of the linear decrease in training progress)
    learning_rate: tuple = (3.5e-4, 5e-5, 0.1, 0.8)
    entropy_weight: tuple = (0.01, 0.001, 0.1, 0.65)       # lambda_H
    exploration_weight: tuple = (0.2, 0.02, 0.05, 0.45)    # eta(z)
    validation_interval: int = 25_000
    validation_seed: int = 4096
    learner_cpus: int = 2
    worker_cpus: int = 2


@dataclass
class Settings:
    environment: EnvironmentSettings = field(default_factory=EnvironmentSettings)
    guidance: GuidanceSettings = field(default_factory=GuidanceSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, values):
        def build(kind, given):
            known = {f.name: f for f in fields(kind)}
            unknown = set(given) - set(known)
            if unknown:
                raise ValueError("unknown %s: %s" % (kind.__name__, sorted(unknown)))
            return kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in given.items()})

        return cls(build(EnvironmentSettings, values.get("environment", {})),
                   build(GuidanceSettings, values.get("guidance", {})),
                   build(TrainingSettings, values.get("training", {})))


def linear_schedule(schedule, progress):
    """Value of a linear schedule (initial, final, start, end) at the training progress z in [0, 1]."""
    initial, final, start, end = schedule
    if progress <= start:
        return initial
    if progress >= end:
        return final
    return initial + (progress - start) / (end - start) * (final - initial)


def prior_attenuation(guidance, progress):
    """Training-progress attenuation delta(z) of the action prior and of the guidance loss."""
    return linear_schedule((1.0, guidance.anneal_final, guidance.anneal_start, guidance.anneal_end), progress)
