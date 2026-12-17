"""Build the sensing field of Porto from the taxi trajectories of the ECML/PKDD 2015 challenge.

    python scripts/prepare_porto.py train.csv

The file train.csv belongs to the data set "Taxi Service Trajectory - Prediction Challenge, ECML PKDD 2015" of the UCI
Machine Learning Repository (https://archive.ics.uci.edu/dataset/339). The script needs the package pandas and about
8 GB of memory. The field is constructed as follows, without the reports of trips with missing data:

  field         window of 7.0 km x 4.5 km with the most position reports on a grid of 100 m
  PoIs          centers of 250 k-means clusters of 2 million reports drawn from the field
  arrivals      a packet arrives at a PoI in a slot of 20 s if at least one report belongs to the PoI, recorded from
                08:00 to 20:00 on the 20 weekdays from 1 to 26 July 2013
  weights       number of reports of the PoI in the whole data set divided by the largest number
  no-fly zones  at most 8 of the largest rectangles on the grid without reports and PoIs, at least 300 m on each side
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LONGITUDES, LATITUDES = (-8.75, -8.45), (41.05, 41.30)      # bounding box of the reports
ORIGIN = (-8.61, 41.15)                                     # origin of the local coordinates
METERS = np.pi / 180.0 * 6371000.0 * np.array([np.cos(np.deg2rad(ORIGIN[1])), 1.0])     # per degree
REPORT_INTERVAL = 15                                        # s
TIME_ZONE = "Europe/Lisbon"
DAYS = pd.bdate_range("2013-07-01", "2013-07-26")
DAY_START, DAY_END, SLOT = 8 * 3600, 20 * 3600, 20          # s
CELL = 100.0                                                # m
WIDTH, HEIGHT = 70, 45                                      # of the field in cells
NUM_POIS, SAMPLE, SEED = 250, 2_000_000, 2015
NUM_ZONES, MIN_SIDE = 8, 3
BLOCK = 5_000_000


def read_reports(path):
    """Positions (longitude, latitude) and times (Unix seconds) of all reports inside the bounding box."""
    positions, times = [], []
    columns = {"TIMESTAMP": np.int64, "MISSING_DATA": str, "POLYLINE": str}
    for trips in pd.read_csv(path, usecols=list(columns), dtype=columns, chunksize=50_000):
        trips = trips[(trips["MISSING_DATA"].str.lower() != "true") & (trips["POLYLINE"].str.len() > 4)]
        if trips.empty:
            continue
        length = trips["POLYLINE"].str.count(r"\],\[").to_numpy() + 1
        values = np.array(",".join(line[2:-2].replace("],[", ",") for line in trips["POLYLINE"]).split(","), dtype=float)
        position = values.reshape(-1, 2).astype(np.float32)
        report = np.arange(len(position)) - np.repeat(np.cumsum(length) - length, length)
        time = np.repeat(trips["TIMESTAMP"].to_numpy(), length) + REPORT_INTERVAL * report
        inside = ((position[:, 0] >= LONGITUDES[0]) & (position[:, 0] < LONGITUDES[1])
                  & (position[:, 1] >= LATITUDES[0]) & (position[:, 1] < LATITUDES[1]))
        positions.append(position[inside])
        times.append(time[inside])
    return np.concatenate(positions), np.concatenate(times)


def to_meters(position):
    return (position.astype(np.float64) - ORIGIN) * METERS


def busiest_window(position):
    """Lower left corner (m) of the field."""
    corner = (np.array([LONGITUDES[0], LATITUDES[0]]) - ORIGIN) * METERS
    nx, ny = np.ceil(np.array([LONGITUDES[1] - LONGITUDES[0], LATITUDES[1] - LATITUDES[0]]) * METERS / CELL).astype(int)
    count = np.zeros(ny * nx, dtype=np.int64)
    for start in range(0, len(position), BLOCK):
        cell = np.floor((to_meters(position[start:start + BLOCK]) - corner) / CELL).astype(np.int64)
        cell = cell[((cell >= 0) & (cell < (nx, ny))).all(axis=1)]
        count += np.bincount(cell[:, 1] * nx + cell[:, 0], minlength=ny * nx)
    total = np.zeros((ny + 1, nx + 1), dtype=np.int64)
    total[1:, 1:] = count.reshape(ny, nx).cumsum(0).cumsum(1)
    window = total[HEIGHT:, WIDTH:] - total[:-HEIGHT, WIDTH:] - total[HEIGHT:, :-WIDTH] + total[:-HEIGHT, :-WIDTH]
    iy, ix = np.unravel_index(np.argsort(window.ravel())[-1], window.shape)
    return corner + np.array([ix, iy]) * CELL


def nearest(points, centers):
    """Index of the nearest center of every point."""
    centers, square = centers.astype(np.float64), (centers.astype(np.float64) ** 2).sum(1)
    blocks = (points[start:start + 250_000].astype(np.float64) for start in range(0, len(points), 250_000))
    return np.concatenate([(square[None, :] - 2.0 * block @ centers.T).argmin(1) for block in blocks])


def kmeans(points, k, rng, iterations=200, tolerance=0.5):
    """Lloyd iterations from a k-means++ initialization until no center moves by more than the tolerance (m)."""
    centers = np.empty((k, 2))
    centers[0] = points[rng.integers(len(points))]
    distance = ((points - centers[0]) ** 2).sum(1)
    for j in range(1, k):
        centers[j] = points[rng.choice(len(points), p=distance / distance.sum())]
        distance = np.minimum(distance, ((points - centers[j]) ** 2).sum(1))
    for _ in range(iterations):
        label = nearest(points, centers)
        size = np.bincount(label, minlength=k)
        mean = np.stack([np.bincount(label, points[:, i], k) for i in (0, 1)], axis=1) / np.maximum(size, 1)[:, None]
        mean[size == 0] = centers[size == 0]
        shift = np.sqrt(((mean - centers) ** 2).sum(1)).max()
        centers = mean
        if shift < tolerance:
            break
    return centers


def arrival_trace(time, poi):
    """Arrival indicator of every PoI and slot."""
    start = pd.Timestamp(DAYS[0], tz=TIME_ZONE).value // 10 ** 9
    end = (pd.Timestamp(DAYS[-1], tz=TIME_ZONE) + pd.Timedelta(days=1)).value // 10 ** 9
    selected = np.flatnonzero((time >= start) & (time < end))
    local = pd.to_datetime(time[selected], unit="s", utc=True).tz_convert(TIME_ZONE)
    day = DAYS.get_indexer(local.tz_localize(None).normalize())
    second = (local.hour * 3600 + local.minute * 60 + local.second).to_numpy()
    recorded = (day >= 0) & (second >= DAY_START) & (second < DAY_END)
    slots = (DAY_END - DAY_START) // SLOT
    arrival = np.zeros((NUM_POIS, len(DAYS) * slots), dtype=np.int8)
    arrival[poi[selected[recorded]], day[recorded] * slots + (second[recorded] - DAY_START) // SLOT] = 1
    return arrival


def empty_rectangles(blocked):
    """Largest rectangles (x0, x1, y0, y1) of free cells off the boundary that are separated by a free cell."""
    height, width = blocked.shape
    found = []
    for x0 in range(1, width - 1):
        free = np.ones(height, dtype=bool)
        free[[0, -1]] = False
        for x1 in range(x0, width - 1):
            free &= ~blocked[:, x1]
            if not free.any():
                break
            edges = np.flatnonzero(np.diff(np.concatenate([[0], free, [0]])))
            for y0, y1 in zip(edges[::2], edges[1::2] - 1):
                if min(x1 - x0, y1 - y0) + 1 >= MIN_SIDE:
                    found.append((x0, x1, int(y0), int(y1)))
    found.sort(key=lambda r: (-(r[1] - r[0] + 1) * (r[3] - r[2] + 1), r[0], r[2]))
    used, chosen = np.zeros_like(blocked), []
    for x0, x1, y0, y1 in found:
        if len(chosen) < NUM_ZONES and not used[y0 - 1:y1 + 2, x0 - 1:x1 + 2].any():
            chosen.append((x0, x1, y0, y1))
            used[y0:y1 + 1, x0:x1 + 1] = True
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="train.csv of the challenge")
    parser.add_argument("--output", type=Path, default=Path("results/reproduced/porto"))
    arguments = parser.parse_args()

    position, time = read_reports(arguments.csv)
    origin, size = busiest_window(position), np.array([WIDTH, HEIGHT]) * CELL
    points, times = [], []
    for start in range(0, len(position), BLOCK):
        point = to_meters(position[start:start + BLOCK]) - origin
        inside = ((point >= 0) & (point < size)).all(axis=1)
        points.append(point[inside].astype(np.float32))
        times.append(time[start:start + BLOCK][inside])
    points, times = np.concatenate(points), np.concatenate(times)
    print("%d reports in the field" % len(points))

    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(points), size=min(SAMPLE, len(points)), replace=False)
    centers = kmeans(points[sample].astype(np.float64), NUM_POIS, rng)
    poi = nearest(points, centers)
    reports = np.bincount(poi, minlength=NUM_POIS)

    blocked = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for cell in (np.floor(points / CELL).astype(int), np.floor(centers / CELL).astype(int)):
        blocked[np.minimum(cell[:, 1], HEIGHT - 1), np.minimum(cell[:, 0], WIDTH - 1)] = True
    for x0, x1, y0, y1 in empty_rectangles(blocked):
        print("no-fly zone from (%d, %d) to (%d, %d) in units of 100 m" % (x0, y0, x1 + 1, y1 + 1))

    arguments.output.mkdir(parents=True, exist_ok=True)
    np.save(arguments.output / "poi_location.npy", centers / size)
    np.save(arguments.output / "poi_weights.npy", reports / reports.max())
    np.savez_compressed(arguments.output / "arrival.npz", arrival=arrival_trace(times, poi))


if __name__ == "__main__":
    main()
