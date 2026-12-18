#!/usr/bin/env python3

import argparse
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen

from shared import estimate_eta, read_config

SCRIPT_DIR = Path(__file__).resolve().parent
GEOFABRIK_EUROPE_URL = "https://download.geofabrik.de/europe"


def download_snapshot(date, output_dir):
    """
    Downloads a single European OSM file corresponding to `date` from Geofabrik and stores it under `output_dir`.
    """

    # Reuse completed downloads when rerunning the script.
    output = output_dir / f"europe-{date:%y%m%d}.osm.pbf"
    if output.is_file():
        print(f"{output} already exists")
        return

    # Stream to a temporary file and publish only after the transfer completes.
    url = f"{GEOFABRIK_EUROPE_URL}/{output.name}"
    print(f"Downloading {url} to {output}")

    with TemporaryDirectory(dir=output_dir) as temp_dir:
        partial = Path(temp_dir) / output.name

        with urlopen(url, timeout=120) as response, partial.open("wb") as target:
            # Refresh progress periodically while streaming the response to disk.
            total = response.length
            downloaded = 0
            started = next_update = monotonic()
            try:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
                    downloaded += len(chunk)
                    now = monotonic()
                    if now >= next_update or downloaded == total:
                        progress = f"{downloaded / 10**9:,.2f} GB"
                        if total:
                            fraction = downloaded / total
                            filled = int(30 * fraction)
                            bar = "#" * filled + "-" * (30 - filled)
                            eta = estimate_eta(started, downloaded, total)
                            progress = f"ETA {eta} | [{bar}] {fraction:6.1%}  {progress} / {total / 10**9:,.2f} GB"
                        print(f"\r{progress:<90}", end="", file=sys.stderr)
                        next_update = now + 0.2
            finally:
                print(file=sys.stderr)

            # Reject incomplete transfers before publishing the file.
            if response.length not in (0, None):
                raise OSError(f"Incomplete download from {url}")
        partial.replace(output)


def main():
    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # Use the selected OSM year or all years in the configured range.
    year = cfg.get("osm", {}).get("use_single_year")
    years = [year] if year is not None else range(cfg["date_start"].year, cfg["date_end"].year + 1)

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    output_dir = data_dir / "osm"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Download the January 1 snapshot for each selected year.
    for year in years:
        download_snapshot(date(year, 1, 1), output_dir)


if __name__ == "__main__":
    main()
