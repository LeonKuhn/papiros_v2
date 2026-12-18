#!/usr/bin/env python3

import argparse
import csv
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing, nullcontext
from datetime import date
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import quote

import rasterio
import xarray as xr

from shared import estimate_eta, polygon_to_bbox, read_config, read_station_locations, streetscale_raster, subselect_raster_at_center

SCRIPT_DIR = Path(__file__).resolve().parent

def run_gdal(command, stage, warnings):
    """
    Run GDAL with a given `command` and collect its diagnostics.
    `stage` is used to separate warnings/errors from cropping and rasterization.
    """

    result = subprocess.run(command, stderr=subprocess.PIPE, text=True, errors="replace")
    for line in result.stderr.splitlines(keepends=True):
        if line.startswith(("Warning ", "Warning:")):
            warnings[stage, line.rstrip()] += 1
        else:
            print(line, end="", file=sys.stderr)

    # GDAL can report a failed feature operation even with exit status zero.
    result.check_returncode()
    for line in result.stderr.splitlines():
        if line.startswith("ERROR "):
            raise RuntimeError(f"{stage} failed for {command[-2]}: {line}")

def crop_station(source, tile, bbox, warnings):
    """
    Crop the input geopackage to the bbox surrounding a monitoring station.
    """

    # Ensure the output directory exists
    tile.parent.mkdir(parents=True, exist_ok=True)

    # Save cropped geopackage to a temporary file and publish it upon completion
    with TemporaryDirectory(dir=tile.parent) as temp_dir:
        partial = Path(temp_dir) / tile.name

        command = [
            "ogr2ogr",
            "-f", "GPKG",           # Write a station GeoPackage
            "-spat", *bbox,         # Select features intersecting the station window
            "-makevalid",           # Repair invalid geometries before rasterization
            "-nlt", "GEOMETRY",     # Permit mixed geometry types after repair
            partial, source,
        ]

        # Replace the previous crop only after GDAL finishes successfully.
        run_gdal(command, "crop", warnings)
        partial.replace(tile)


def raster_bounds(grid_lon_coords, grid_lat_coords):
    """
    Return the outer pixel edges for rasterization and the EEA coverage check.

    The grid coordinates mark pixel centers, while gdal_rasterize -te expects
    pixel edges. Using the centers directly would shrink the raster by half a
    pixel on each side.
    """
    half_lon = (grid_lon_coords[-1] - grid_lon_coords[0]) / (2 * (len(grid_lon_coords) - 1))
    half_lat = (grid_lat_coords[-1] - grid_lat_coords[0]) / (2 * (len(grid_lat_coords) - 1))
    return grid_lon_coords[0] - half_lon, grid_lat_coords[0] - half_lat, grid_lon_coords[-1] + half_lon, grid_lat_coords[-1] + half_lat


def check_eea_coverage(source, windows):
    """
    Yield station, layer and coverage status for rasterization windows outside or partly inside the geopackage's bounds.
    """

    # Read each layer's recorded bounds of the geopackage.
    with closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as database:
        layers = database.execute(
            "SELECT table_name, min_x, min_y, max_x, max_y FROM gpkg_contents "
            "WHERE table_name IN ('lines', 'multipolygons')"
        ).fetchall()

    # Check for not-covered and partially covered raterization windows for each geopackage layer
    for layer, west, south, east, north in layers:
        for station, _, grid in windows:
            left, bottom, right, top = raster_bounds(*grid)
            if right <= west or left >= east or top <= south or bottom >= north:
                yield station, layer, "missing"
            elif left < west or right > east or bottom < south or top > north:
                yield station, layer, "partial"


def rasterize_station(tile, output_fn, grid_lon_coords, grid_lat_coords, warnings):
    """
    Rasterize buildings and highway classes from one station's tile.
    Save the masks as NetCDF-4 and report empty rasters.
    """

    # read all highway classes present in the tile
    with closing(sqlite3.connect(f"{tile.resolve().as_uri()}?mode=ro", uri=True)) as database:
        road_types = [row[0] for row in database.execute(
            "SELECT DISTINCT highway FROM lines WHERE highway IS NOT NULL ORDER BY highway"
        )]

    # define the source layer and attribute filter for each mask
    masks = [("buildings", "multipolygons", "building IS NOT NULL")]
    for highway_class in road_types:
        value = highway_class.replace("'", "''")
        masks.append((f"highway_{quote(highway_class, safe='')}", "lines", f"highway = '{value}'"))

    bounds = raster_bounds(grid_lon_coords, grid_lat_coords)

    # rasterize each mask and arrange the rows south to north
    # save the output to a temporary file and publish it upon completion
    output_fn.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_fn.parent) as temp_dir:
        masks_data = {}
        for name, layer, where in masks:
            raster_path = Path(temp_dir) / f"{name}.tif"
            command = [
                "gdal_rasterize",
                "-q",              # Suppress the GDAL progress meter
                "-of", "GTiff",    # Write to a temporary GeoTIFF file
                "-ot", "Byte",     # Store the binary mask as unsigned 8-bit integers
                "-init", "0",      # Initial pixel value = 0
                "-burn", "1",      # Rasterized class is present = 1
                "-l", layer,       # Select the corresponding layer
                "-where", where,   # Select buildings or single highway class
                "-te", *(str(edge) for edge in bounds),  # Set raster extent
                "-ts",                          # Set the raster size in pixels
                str(len(grid_lon_coords)),      # Number of columns
                str(len(grid_lat_coords)),      # Number of rows
                tile,              # Input filename
                raster_path,       # Output filename (temporary GeoTIFF)
            ]

            run_gdal(command, "rasterize", warnings)

            # read the mask and reverse the row order to match latitude
            with rasterio.open(raster_path) as raster:
                masks_data[name] = (("latitude", "longitude"), raster.read(1)[::-1])

        # save all masks in one compressed NetCDF4 file
        dataset = xr.Dataset(masks_data, coords={"latitude": grid_lat_coords, "longitude": grid_lon_coords})
        dataset.latitude.attrs["units"] = "degrees_north"
        dataset.longitude.attrs["units"] = "degrees_east"
        encoding = {name: {"zlib": True, "complevel": 4, "_FillValue": None} for name in masks_data}
        partial = Path(temp_dir) / output_fn.name
        dataset.to_netcdf(partial, engine="netcdf4", encoding=encoding)
        partial.replace(output_fn)

    # Determine whether buildings or roads are empty
    buildings_empty = not dataset["buildings"].values.any()
    roads_empty = not any(dataset[name].values.any() for name in masks_data if name.startswith("highway_"))
    return buildings_empty, roads_empty


def process_station(job):
    """
    Worker function that treats a single station; to be distributed across workers.
    """

    # Always rasterize the newly saved crop.
    source, tile, output, bbox, grid = job
    warnings = Counter()

    try:
        crop_station(source, tile, bbox, warnings)
        empty_masks = rasterize_station(tile, output, *grid, warnings)
    except (subprocess.CalledProcessError, RuntimeError) as error:
        return tile, warnings, None, error

    return tile, warnings, empty_masks, None


def write_report(path, header, rows):
    """
    Write one of the warning reports for a given geopackage.
    """

    # Sort rows so worker completion order does not affect the CSV.
    with path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(header)
        writer.writerows(sorted(rows))


def main():
    """
    Crop and rasterize contents of the Europe-wide geopackage files for each monitoring station.

    First, the Europe-wide geopackage is cropped to a suitable window centered around each station.
    The window extent is defined in `config.toml`.

    Second, the cropped geopackages are rasterized and stored as NetCDF-4 files.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    parser.add_argument("--workers", "-w", type=int, default=1, help="Number of concurrent workers (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    cfg = read_config(args.config)

    # determine the data directory and read station coordinates
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    osm_dir = data_dir / "osm"
    crop_dir = osm_dir / "cropped"
    raster_dir = osm_dir / "rasterized"

    # use station coordinates from the merged EEA dataset
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")

    # Use the same snapshot years as download_osm.py and pbf_to_gpkg.py.
    year = cfg.get("osm", {}).get("use_single_year")
    years = [year] if year is not None else range(cfg["date_start"].year, cfg["date_end"].year + 1)

    # prepare crop bounds and DEM-aligned pixel centers for each station
    extent = cfg["raster"]["extent"]
    resolution = cfg["raster"]["resolution"]
    half_extent = extent / 2
    raster = streetscale_raster(polygon_to_bbox(cfg["spatial_polygon"]), resolution)

    # determine the list of windows to process
    windows = []
    for station, lat, lon in zip(stations, latitudes.values, longitudes.values):
        bounds = (lon - half_extent, lat - half_extent, lon + half_extent, lat + half_extent)
        bbox = tuple(f"{coordinate:.7f}" for coordinate in bounds)
        grid_lon, grid_lat = subselect_raster_at_center(raster, lon, lat, extent)
        grid = grid_lon[0, :], grid_lat[:, 0]
        windows.append((station, bbox, grid))

    # Collect warnings correspondings to each geopackage
    coverage_rows = {}
    warning_rows = {}
    empty_rows = {}

    # Schedule station jobs for each available GeoPackage.
    jobs = []
    for year in years:
        year_jan_1 = date(year, 1, 1)
        input_fn = osm_dir / f"europe-{year_jan_1:%y%m%d}.gpkg"

        if not input_fn.is_file():
            print(f"Warning: Missing GeoPackage {input_fn}. Skipping {year}.")
            continue

        # coverage warnings can be obtained here already
        coverage_rows[year] = [(year, *row) for row in check_eea_coverage(input_fn, windows)]
        # GDAL warnings and empty masks are identified during rasterization.
        warning_rows[year] = []
        empty_rows[year] = []

        crop_dir_year = crop_dir / str(year)
        raster_dir_year = raster_dir / str(year)
        raster_dir_year.mkdir(parents=True, exist_ok=True)

        # Schedule every station regardless of coverage.
        for station, bbox, grid in windows:
            tile = crop_dir_year / f"{station}.gpkg"
            output = raster_dir_year / f"{station}.nc"
            jobs.append((input_fn, tile, output, bbox, grid))

    # Preserve the previous warning report when there is no work.
    if not jobs:
        print("No station files to process.")
        return

    # set up multiprocessing
    started = monotonic()

    use_mp = args.workers > 1
    if use_mp:
        worker_pool = get_context("spawn").Pool(args.workers)
    else:
        worker_pool = nullcontext()

    # Collect worker results in the main process as stations finish.
    with worker_pool as pool:
        if use_mp:
            results = pool.imap_unordered(process_station, jobs)
        else:
            results = map(process_station, jobs)

        for completed, (output, warnings, empty_masks, error) in enumerate(results, start=1):
            if error is not None:
                raise error

            # Repeated GDAL messages should share a row but count as separate warnings.
            year = int(output.parent.name)
            warning_rows[year].extend((year, output.stem, stage, message, count) for (stage, message), count in warnings.items())

            # Track stations with an empty building mask or no rasterized roads.
            if any(empty_masks):
                empty_rows[year].append((year, output.stem, *empty_masks))
            print(f"ETA {estimate_eta(started, completed, len(jobs))} | [{completed}/{len(jobs)}] {output.parent.name} {output.stem}")

    # If not empty, write each report, specific to the processing of one geopackage file, after processing completes.
    for year in coverage_rows:
        if coverage_rows[year]:
            path = osm_dir / f"coverage_{year}.csv"
            write_report(path, ["year", "station", "layer", "coverage"], coverage_rows[year])
            print(f"EEA coverage report written to {path} ({len(coverage_rows[year])} issues).")

        if warning_rows[year]:
            path = osm_dir / f"gdal_warnings_{year}.csv"
            write_report(path, ["year", "station", "stage", "warning", "count"], warning_rows[year])
            count = sum(row[-1] for row in warning_rows[year])
            print(f"GDAL warning report written to {path} ({count} warnings).")

        if empty_rows[year]:
            path = osm_dir / f"empty_rasterizations_{year}.csv"
            write_report(path, ["year", "station", "buildings_empty", "roads_empty"], empty_rows[year])
            print(f"Empty rasterization report written to {path} ({len(empty_rows[year])} stations).")


if __name__ == "__main__":
    main()
