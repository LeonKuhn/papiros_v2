#!/usr/bin/env python3

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from shared import read_config

SCRIPT_DIR = Path(__file__).resolve().parent

def collect_road_types(gpkg_files):
    """
    Return the sorted, distinct highway tag values from the supplied GeoPackages.
    """

    # Read the lines layer of each GeoPackage in read-only mode.
    road_types = set()
    for path in gpkg_files:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as database:
            rows = database.execute("SELECT DISTINCT highway FROM lines WHERE highway IS NOT NULL")
            road_types.update(highway for (highway,) in rows)

    return sorted(road_types)

def main():
    """
    Collect highway tag values from the GeoPackages in the OSM data directory
    and write them to road_types.txt, one value per line.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()
    cfg = read_config(args.config)

    # determine the directory shared by the GeoPackages and PBF snapshots
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    osm_dir = data_dir / "osm"
    out_fn = osm_dir / "road_types.txt"

    # collect highway tags from the available GeoPackages
    gpkg_files = sorted(osm_dir.glob("*.gpkg"))
    road_types = collect_road_types(gpkg_files)

    # write the sorted list alongside the PBF snapshots
    with out_fn.open("w", encoding="utf-8") as target:
        for road_type in road_types:
            print(road_type, file=target)

    print(f"Saved {len(road_types)} road types to {out_fn}")

if __name__ == "__main__":
    main()
