#!/usr/bin/env python3

import argparse
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from shared import read_config

SCRIPT_DIR = Path(__file__).parent

def input_percent(progress_file):
    """
    Decodes the conversion progress as written to the temporary `progress_file` by osmium.
    Each dot following a percentag enumber amounts to an additional 2.5 %-
    """

    ticks = re.match(rb"[0-9][0-9.]*", progress_file.read_bytes())
    if ticks is None:
        return None
    milestone, dots = re.search(rb"(\d+)(\.*)$", ticks[0]).groups()
    return int(milestone) + 2.5 * len(dots)

def convert_osm_pbf(input_fn, output_fn):
    """
    Convert a single osm.pbf file (`input_fn`) to an indexed geopackage and save under `output_fn`.
    """

    # Filter by tags (highways and buildings); this speed up the script considerably
    with TemporaryDirectory(dir=output_fn.parent) as temp_dir:
        filtered_fn = Path(temp_dir) / "roads-buildings.osm.pbf"
        print(f"Filtering highways and buildings from {input_fn}")
        print("A progress bar will appear shortly below (usually after ~1 minute)")

        # Command for filtering
        subprocess.run(
            [
                "osmium", "tags-filter",    # Match the filter tags
                "--progress",               # Show progress
                "-o", filtered_fn,          # Save filtered osm.pbf file to `filtered_fn`
                input_fn,                   # Input file
                "w/highway",                # Filter highways
                "a/building",               # Filter buildings
            ],
            check=True,
        )

        print(f"Converting filtered PBF to Geopackage ({output_fn})")
        print(f"Progress might stall significantly throughout the run. Total expected runtime is approx. 2:30 h (2018) up to 6:00 h (2025).")
        start_time = monotonic()
        temp_fn = Path(temp_dir) / output_fn.name  # temporary output file
        progress_file = Path(temp_dir) / "progress.log"  # ogr2ogr writes progress to a file, which we read to estimate progress

        # Command for conversion to geopackage
        command = [
            "ogr2ogr",
            "--config", "CPL_TMPDIR", temp_dir,             # Put GDAL scratch files in temporary folder
            "--config", "SQLITE_TMPDIR", temp_dir,          # Put SQLite scratch files in temporary folder
            "-progress",                    # Show progress
            "-f", "GPKG",                   # Write a Geopackage
            "-lco", "SPATIAL_INDEX=YES",    # Layer creation option: Build spatial index
            temp_fn,              # Temporary output filename
            filtered_fn,          # Input filename
            "lines",              # Copy the OSM line layer used for highway rasterization.
            "multipolygons",      # Copy the OSM polygon layer used for building rasterization.
        ]

        # Read progress from stdout and capture GDAL's stderr in the temporary directory.
        log_path = output_fn.with_suffix(".ogr2ogr.log")
        temp_log = Path(temp_dir) / log_path.name
        with progress_file.open("wb") as progress, temp_log.open("wb") as log, \
                subprocess.Popen(command, stdout=progress, stderr=log) as process:
            while True:
                try:
                    process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    seconds = monotonic() - start_time
                    elapsed = timedelta(seconds=int(seconds))
                    percent = input_percent(progress_file)
                    progress_status = f"{percent:5.1f}%" if percent is not None else "   --%"
                    message = f"Progress: {progress_status} | Elapsed {elapsed}"
                    if percent is None:
                        message += " | Waiting for GDAL progress"
                    elif percent == 100:
                        message += " | Finalizing GeoPackage"
                    print(message)

        # Keep the log only if GDAL wrote diagnostics.
        if temp_log.stat().st_size:
            temp_log.replace(log_path)
            print(f"ogr2ogr wrote diagnostics. Check {log_path} for details.", file=sys.stderr)

        # write the final Geopackage after successful conversion
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        output_fn.hardlink_to(temp_fn)

    # report total runtime, including filtering
    elapsed = timedelta(seconds=int(monotonic() - start_time))
    print(f"100% | Saved {output_fn} in {elapsed}")
    return 0

def main():
    """
    Convert osm.pbf files from Geofabrik to spatially indexed GeoPackages.
    In order to speed the operation up, highways and buildings are filtered out first.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")

    cfg = read_config(parser.parse_args().config)

    # determine the shared directory for downloaded and station_level data
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    osm_dir = data_dir / "osm"

    # Use the same snapshot years as download_osm.py.
    year = cfg.get("osm", {}).get("use_single_year")
    years = [year] if year is not None else range(cfg["date_start"].year, cfg["date_end"].year + 1)

    # Convert the January 1 snapshot for each selected year.
    for year in years:

        # year truncated to 1 January
        year_jan_1 = date(year, 1, 1)

        # input / output filenames
        source = osm_dir / f"europe-{year_jan_1:%y%m%d}.osm.pbf"
        output = osm_dir / f"europe-{year_jan_1:%y%m%d}.gpkg"

        # skip, if output file already exists
        if output.is_file():
            print(f"{output} already exists and will be skipped")
            continue

        # skip, if input file does not exist
        if not source.is_file():
            print(f"Missing OSM input file {source}.")
            continue

        # run the conversion to geopackage
        convert_osm_pbf(source, output)


if __name__ == "__main__":
    main()
