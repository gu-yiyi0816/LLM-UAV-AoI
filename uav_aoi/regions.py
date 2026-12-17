"""The three sensing regions: field size, start positions, no-fly zones, and data of the points of interest (PoIs).

Coordinates are given in units of 100 m (``grid_scale``). A no-fly zone is a quadrilateral, listed by its vertices.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .settings import ROOT


@dataclass(frozen=True)
class Region:
    size: tuple               # (L_x, L_y)
    start_positions: tuple    # of UAVs 1 to 4
    no_fly_zones: tuple


REGIONS = {
    "beijing": Region(
        size=(78.244, 40.56),
        start_positions=((40, 20), (40.5, 20.5), (39.5, 19.5), (40, 20.5)),
        no_fly_zones=(
            ((28.39, 6.64), (36.87, 6.64), (36.87, 8.85), (28.39, 8.85)),
            ((15.15, 16.56), (18.44, 16.56), (18.44, 22.12), (15.15, 22.12)),
            ((9.96, 28.32), (13.64, 28.32), (13.64, 30.90), (9.96, 30.90)),
            ((28.58, 21.98), (36.32, 21.98), (36.32, 27.29), (28.58, 27.29)),
            ((44.29, 26.14), (50.44, 26.14), (50.44, 28.72), (44.29, 28.72)),
            ((65.13, 28.40), (74.01, 28.40), (74.01, 32.89), (65.13, 32.89)),
            ((20.02, 34.88), (34.99, 34.88), (34.99, 38.53), (20.02, 38.53)),
        ),
    ),
    "san_francisco": Region(
        size=(66.8, 44.91),
        start_positions=((33, 22), (33.5, 22.5), (32.5, 22.5), (33, 22.5)),
        no_fly_zones=(
            ((47.0148, 19.0986), (48.4138, 19.0986), (48.4138, 20.0440), (47.0148, 20.0440)),
            ((50.9619, 16.2149), (52.4108, 15.9312), (53.2601, 20.1859), (51.8112, 20.4222)),
            ((54.0595, 15.8367), (54.9589, 15.0803), (56.4577, 16.4512), (55.6084, 17.3022)),
            ((55.4585, 15.1276), (57.1572, 14.9858), (57.2571, 15.8840), (55.5085, 15.9312)),
            ((55.8586, 18.8949), (59.2560, 15.8221), (60.5547, 16.9713), (57.2571, 20.0913)),
            ((47.9141, 25.2441), (50.9619, 22.4077), (52.5107, 23.9678), (49.6129, 26.8042)),
            ((60.0051, 23.1168), (61.8037, 21.4422), (62.9529, 21.6986), (61.1542, 23.9678)),
            ((35.2736, 37.1571), (41.2691, 31.2952), (44.7665, 34.5571), (38.6711, 40.4190)),
        ),
    ),
    "porto": Region(
        size=(70.0, 45.0),
        start_positions=((35.0, 22.5), (35.5, 23.0), (34.5, 23.0), (35.0, 23.0)),
        no_fly_zones=(((1.0, 1.0), (10.0, 1.0), (10.0, 6.0), (1.0, 6.0)),),
    ),
}


@dataclass(frozen=True)
class PoIData:
    positions: np.ndarray       # x_p in coordinate units
    weights: np.ndarray         # w_p
    arrival_rates: np.ndarray   # lambda_p, packets per slot


@lru_cache(maxsize=None)
def load_pois(name):
    """PoI positions, priority weights, and arrival rates of a region.

    The arrival rate of a PoI is the empirical arrival frequency of its trace in the data set.
    """
    folder = ROOT / "data" / name
    positions = np.load(folder / "poi_location.npy").reshape(-1, 2) * np.asarray(REGIONS[name].size)
    weights = np.load(folder / "poi_weights.npy").reshape(-1)
    trace = folder / "arrival.npy"
    arrivals = np.load(trace) if trace.exists() else np.load(folder / "arrival.npz")["arrival"]
    data = PoIData(positions, weights, (arrivals > 0).mean(axis=1))
    for array in (data.positions, data.weights, data.arrival_rates):
        array.setflags(write=False)
    return data


def start_positions(name, num_uavs):
    """Start positions of the fleet. UAVs 5 to 8 start around the first position at a spacing of 50 m."""
    region = REGIONS[name]
    positions = [list(map(float, p)) for p in region.start_positions[:num_uavs]]
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    x0, y0 = positions[0]
    ring = 1
    while len(positions) < num_uavs:
        for dx, dy in directions:
            candidate = [min(max(x0 + dx * 0.5 * ring, 0.0), region.size[0]),
                         min(max(y0 + dy * 0.5 * ring, 0.0), region.size[1])]
            taken = any(abs(candidate[0] - x) < 1e-6 and abs(candidate[1] - y) < 1e-6 for x, y in positions)
            if not taken and len(positions) < num_uavs:
                positions.append(candidate)
        ring += 1
    return np.asarray(positions, dtype=np.float64)
