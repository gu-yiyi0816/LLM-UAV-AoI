"""Download trained policies (8.5 MB each) into the folder policies/.

    python scripts/download_policies.py default      U = 3 in Beijing and San Francisco, threshold and packet sweeps (12 files)
    python scripts/download_policies.py fleet        U = 1 to 8 in Beijing and San Francisco, fleet sweep (96 files)
    python scripts/download_policies.py regions      U = 3 in all regions, comparison of the regions and trajectory maps (18 files)
    python scripts/download_policies.py profiles     all semantic profiles (36 files)
    python scripts/download_policies.py all          all of them (126 files, 1.1 GB)

Files that exist are kept. The checksums are those of policies/SHA256SUMS.
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import _path  # noqa: F401

from uav_aoi.experiments import LEARNED, cases

URL = "https://github.com/gu-yiyi0816/LLM-UAV-AoI/releases/download/v1.0/"
SETS = {"default": ("threshold",), "fleet": ("fleet",), "regions": ("regions",), "profiles": ("profiles",),
        "all": ("fleet", "regions", "profiles")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", choices=tuple(SETS))
    folder = Path("policies")
    checksums = {name: checksum for checksum, name in
                 (line.split() for line in (folder / "SHA256SUMS").read_text().splitlines())}
    names = sorted({case.policy + ".pt" for experiment in SETS[parser.parse_args().set]
                    for case in cases(experiment, schemes=LEARNED)})
    for k, name in enumerate(names, start=1):
        path = folder / name
        if path.exists():
            continue
        print("%d of %d: %s" % (k, len(names), name), flush=True)
        with urllib.request.urlopen(URL + name) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != checksums[name]:
            raise SystemExit("%s is damaged, please repeat the download" % name)
        path.write_bytes(data)
    print("%d policies in %s" % (len(names), folder))


if __name__ == "__main__":
    main()
