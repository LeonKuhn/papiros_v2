#!/usr/bin/env python3

import argparse
from pathlib import Path

from tropomi_downloader_mpic import download

from shared import read_config

SCRIPT_DIR = Path(__file__).parent

def main():
    """
    Download orbital TROPOMI data for selected air pollutants.

    Uses the `tropomi_downloader_mpic` utility, installed via `python -m pip install tropomi_downloader_mpic`.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # define the requested date range, including both boundary days.
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]
    products = cfg["tropomi"]

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    output_dir = data_dir / "tropomi"

    # send earthaccess's progress bars to stdout alongside download messages.
    for product in products:
        download(
            product,
            date_start=date_start,
            date_end=date_end,
            output_dir=output_dir,
        )

if __name__ == "__main__":
    main()
