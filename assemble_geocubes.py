#!/usr/bin/env python3

import argparse
import sys
from contextlib import nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import unquote

import xarray as xr

from shared import estimate_eta, read_config

SCRIPT_DIR = Path(__file__).resolve().parent

def assemble_geocube(osm, dem, osmlu, corso, street_groups, land_use_groups):
    """
    Combine the grouped OSM masks, elevation, and CORSO emissions in one dataset.
    """

    # require matching pixel centers across all input layers
    osm, dem, osmlu, corso = xr.align(osm, dem, osmlu, corso, join="exact")

    # assign each raw highway mask to its configured group
    group_by_type = {road_type: group for group, road_types in street_groups.items() for road_type in road_types}
    highway_masks = {group: xr.zeros_like(osm.buildings) for group in street_groups}
    for name in osm.data_vars:
        if name.startswith("highway_"):
            road_type = unquote(name.removeprefix("highway_"))
            group = group_by_type.get(road_type, "other_or_unknown")
            highway_masks[group] = highway_masks[group] | osm[name]

    # combine the land-use codes into masks while preserving NoData pixels
    land_use = osmlu["land_use"]
    valid_land_use = land_use.notnull() & (land_use != 0)
    land_use_masks = {
        f"osmlanduse_{group}": land_use.isin(codes).where(valid_land_use)
        for group, codes in land_use_groups.items()
    }

    # keep each feature as a named variable with its own dtype and metadata
    masks = {
        "osm_buildings": osm.buildings,
        **{f"osm_streets_{group}": mask for group, mask in highway_masks.items()},
        **land_use_masks,
    }
    data_vars = {name: mask.assign_attrs(units="1") for name, mask in masks.items()}
    data_vars["copernicus_dem_elevation"] = dem.elevation
    data_vars.update({f"corso_{name.removesuffix('_kty')}": data for name, data in corso.data_vars.items()})
    cube = xr.Dataset(data_vars, attrs={"corso_year": corso.attrs["year"]})
    return cube.transpose("longitude", "latitude")

def process_station(job, *, corso_variables, street_groups, land_use_groups):
    """
    Assemble and save one station-year geocube, then return its output path.
    """

    # open the input files
    osm_fn, dem_fn, osmlu_fn, corso_fn, out_fn = job
    out_fn.parent.mkdir(parents=True, exist_ok=True)
    with (
        xr.open_dataset(osm_fn) as osm,
        xr.open_dataset(dem_fn) as dem,
        xr.open_dataset(osmlu_fn) as osmlu,
        xr.open_dataset(corso_fn) as corso,
        TemporaryDirectory(dir=out_fn.parent) as temp_dir,
    ):

        # assemble geocube
        cube = assemble_geocube(osm, dem, osmlu, corso[corso_variables], street_groups, land_use_groups)

        # write to disk
        partial_fn = Path(temp_dir) / out_fn.name
        encoding = {name: {"zlib": True, "complevel": 4} for name in cube.data_vars}
        cube.to_netcdf(partial_fn, engine="netcdf4", encoding=encoding)
        partial_fn.replace(out_fn)

    return out_fn

def main():
    """
    Assemble one NetCDF geocube per available station.
    This includes grouped OSM data, grouped OSMlanduse data, elevation data from Copernicus DEM, and CORSO point-source emissions
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--workers", "-w", type=int, default=1, help="Number of station-year workers (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    cfg = read_config(args.config)

    # determine data directories
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    osm_dir = data_dir / "osm" / "rasterized"
    dem_dir = data_dir / "copernicus_dem"
    osmlu_dir = data_dir / "osmlu" / "rasterized"
    corso_dir = data_dir / "corso" / "rasterized"

    # determine groups for OSM and OSMlanduse
    street_groups = cfg["osm"]["street_groups"]
    land_use_groups = cfg["osmlu"]["land_use_groups"]
    corso_variables = cfg["corso"]["variables"]

    # Use the same snapshot years as crop_and_rasterize_osm.py.
    year = cfg["osm"].get("use_single_year")
    years = [year] if year is not None else range(cfg["date_start"].year, cfg["date_end"].year + 1)

    # create list of jobs to distribute across processes
    jobs = []
    for year in years:
        for osm_fn in sorted((osm_dir / str(year)).glob("*.nc")):
            dem_fn = dem_dir / osm_fn.name
            if not dem_fn.is_file():
                print(f"Warning: Missing DEM {dem_fn}. Skipping {year} {osm_fn.stem}.", file=sys.stderr)
                continue
            osmlu_fn = osmlu_dir / osm_fn.name
            if not osmlu_fn.is_file():
                print(f"Warning: Missing OSMlanduse raster {osmlu_fn}. Skipping {year} {osm_fn.stem}.", file=sys.stderr)
                continue
            corso_fn = corso_dir / osm_fn.name
            if not corso_fn.is_file():
                print(f"Warning: Missing CORSO raster {corso_fn}. Skipping {year} {osm_fn.stem}.", file=sys.stderr)
                continue
            out_fn = data_dir / "geocubes" / str(year) / osm_fn.name
            jobs.append((osm_fn, dem_fn, osmlu_fn, corso_fn, out_fn))

    # prepare the worker function and multiprocessing pool
    worker_fn = partial(process_station, corso_variables=corso_variables, street_groups=street_groups, land_use_groups=land_use_groups)
    started = monotonic()
    use_mp = args.workers > 1
    if use_mp:
        worker_pool = get_context("spawn").Pool(args.workers)
    else:
        worker_pool = nullcontext()

    with worker_pool as pool:
        if use_mp:
            results = pool.imap_unordered(worker_fn, jobs)
        else:
            results = map(worker_fn, jobs)

        # report each completed cube from the main process
        for completed, out_fn in enumerate(results, start=1):
            print(f"ETA {estimate_eta(started, completed, len(jobs))} | [{completed}/{len(jobs)}] {out_fn}", flush=True)

if __name__ == "__main__":
    main()
