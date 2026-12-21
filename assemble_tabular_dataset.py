#!/usr/bin/env python3

import argparse
import csv
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

from shared import read_config

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760

def report_coordinate_differences(left, right, left_name, right_name, coordinates=("time", "station"), *, reported_rows):
    """
    Collect a CSV row for each direction of mismatch.
    `reported_rows` is an initially empty list, that is populated in place while the function runs,
    to report coordinate differences in a final report.
    """

    def _format_hour_ranges(values):
        """
        Helper function that takes a list of time hourly time coordinates and
        condenses consecutive hours into time-ranges.
        """

        hours = values.sort_values()
        breaks = np.flatnonzero(hours[1:] - hours[:-1] != timedelta(hours=1)) + 1

        # Show inclusive endpoints and print isolated hours only once.
        ranges = []
        for start, stop in zip([0, *breaks], [*breaks, len(hours)]):
            first, last = hours[start], hours[stop - 1]
            ranges.append(str(first) if first == last else f"{first} to {last}")

        return ", ".join(ranges)

    for coordinate in coordinates:
        a = left.indexes[coordinate]
        b = right.indexes[coordinate]
        only_left = a.difference(b, sort=False)
        only_right = b.difference(a, sort=False)

        # Skip matching coordinates.
        if only_left.empty and only_right.empty:
            continue

        # Record each direction of mismatch separately.
        shared = len(a.intersection(b))
        for name, other, values in ((left_name, right_name, only_left), (right_name, left_name, only_right)):
            if not values.empty:
                # Group consecutive hours into inclusive ranges.
                labels = _format_hour_ranges(values) if coordinate == "time" else ", ".join(map(str, values))
                reported_rows.append((coordinate, name, other, shared, len(values), labels))


def report_geocube_differences(eea_ds, geocube_dir, *, reported_rows, use_single_year=None):
    """
    Compare EEA coverage with annual geocubes stored as <year>/<station>.nc.
    Require one file per station for the selected snapshot or for each EEA year.

    `reported_rows` is an initially empty list, that is populated in place while the function runs,
    to report coordinate differences in a final report.

    If `use_single_year` is an integer, check only that year's geocubes for the entire EEA period.
    If omitted, check geocubes for each year represented in the EEA timestamps.
    """

    # Ignore unrelated snapshots when one year covers the entire EEA period.
    if use_single_year is None:
        years = np.unique(eea_ds.time.dt.year.values)
        pattern = "[0-9][0-9][0-9][0-9]/*.nc"
        source = "EEA"
    else:
        years = [use_single_year]
        pattern = f"{use_single_year}/*.nc"
        source = "osm.use_single_year"

    # Derive station coverage from file paths.
    stations_by_year = {}
    for path in geocube_dir.glob(pattern):
        stations_by_year.setdefault(int(path.parent.name), []).append(path.stem)

    # Report entire missing or extra years once, then compare stations per shared year.
    expected = xr.Dataset(coords={"year": years})
    available = xr.Dataset(coords={"year": sorted(stations_by_year)})
    report_coordinate_differences(expected, available, source, "geocubes", coordinates=("year",), reported_rows=reported_rows)
    for year in years:
        if year in stations_by_year:
            geocubes = xr.Dataset(coords={"station": sorted(stations_by_year[year])})
            report_coordinate_differences(eea_ds, geocubes, "EEA", f"geocubes {year}", coordinates=("station",), reported_rows=reported_rows)


def compute_temporal_features(ds):
    """
    Encode local solar time, local weekday and the Northern Hemisphere seasonal cycle.
    """

    # Compute diurnal and weekly phase
    time = ds.time
    local_hour = ds.longitude.astype("float64") / 15 + time.dt.hour.chunk(time=CHUNK_HOURS)
    phases = {
        "diurnal_phase": (local_hour % 24) / 24,
        "weekly_phase": ((local_hour + 24 * time.dt.dayofweek) % 168) / 168,
    }

    # Compute the Northern Hemisphere seasonal phase
    last_day = xr.where(time.dt.is_leap_year, 366, 365)
    seasonal = (time.dt.dayofyear - 1) / (last_day - 1)
    phases["northern_hemisphere_seasonal_phase"] = xr.where(ds.latitude >= 0, seasonal.chunk(time=CHUNK_HOURS), np.nan)

    # Encode each cycle using its sine/cosine representation
    features = xr.Dataset()
    for name, phase in phases.items():
        angle = 2 * np.pi * phase
        features[f"{name}_sin"] = np.sin(angle).astype("float32", keep_attrs=False)
        features[f"{name}_cos"] = np.cos(angle).astype("float32", keep_attrs=False)

    # Encode UTC calendar year
    features["year"] = time.dt.year.astype("int32")
    return features


def merge_sources(eea_ds, era5_ds, cams_ds, satellite_ds, *, reported_rows):
    """
    Report coordinate differences and merge all sources on the EEA (station, time) grid.

    Treats `eea_ds` as the authorative dataset with respect to station-time coordinates.
    If a coordinate is missing in the other datasets, they will be filled with NaN in the merged dataset.
    If one of the other datasets contains a coordinate, that `eea_ds` does not contain, it will be dropped.
    """

    # Report missing and extra labels before reindexing hides them.
    for name, ds in (("ERA5", era5_ds), ("CAMS", cams_ds), ("Satellite", satellite_ds)):
        report_coordinate_differences(eea_ds, ds, "EEA", name, reported_rows=reported_rows)

    # Keep EEA station metadata and discard redundant coordinates from other sources.
    grid = {"station": eea_ds.station, "time": eea_ds.time}
    era5 = era5_ds.reset_coords(drop=True).reindex(**grid)
    cams = cams_ds.reset_coords(drop=True).reindex(**grid)

    # `flags` keep track of the Boolean flags contained in the satellite data
    flags = {name: False for name, data in satellite_ds.data_vars.items() if data.dtype == bool}
    satellite = satellite_ds.reset_coords(drop=True).reindex(**grid, fill_value=flags).chunk(time=CHUNK_HOURS)

    # Prefix all variables to describe from what data source they originate
    datasets = []
    for prefix, source in [("eea", eea_ds), ("era5", era5), ("cams_glob_ant", cams), ("satellite", satellite)]:
        datasets.append(source.rename_vars({name: f"{prefix}_{name}" for name in source.data_vars}))

    return xr.merge(datasets, join="exact").transpose("station", "time")


def save_dataset(ds, destination):
    """
    Write the combined data to a NetCDF-4 file on disk.
    """

    # store hourly fields one station at a time, keeping year on the time axis alone.
    chunks = (1, min(CHUNK_HOURS, ds.sizes["time"]))
    encoding = {name: {"zlib": True, "complevel": 1, "chunksizes": chunks} for name, data in ds.data_vars.items() if data.ndim == 2}

    # save to disk with progress bar
    with ProgressBar(dt=0.5):
        ds.drop_encoding().to_netcdf(destination, engine="netcdf4", encoding=encoding)


def main():
    """
    Merge EEA, ERA5, CAMS and satellite data into one hourly NetCDF-4 file.

    Also adds derived temporal features such as diurnal phase.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # determine the CAMS-GLOB-ANT directory (depends on selected version)
    cams_config = cfg["cams_glob_ant"]
    cams_dir = data_dir / "cams_glob_ant" / f"v{cams_config['version']}"

    # Determine the output path
    output_fn = data_dir / "tabular_data.nc"
    output_fn.parent.mkdir(parents=True, exist_ok=True)
    coordinate_misalignment_report_fn = data_dir / "coordinate_misalignment.csv"

    # for runs that use only the newest yearly OSM data
    use_single_year = cfg["osm"].get("use_single_year")

    # Read many station records per Dask task while keeping the on-disk chunks small
    chunks = {"station": 128, "time": CHUNK_HOURS}
    with (
        xr.open_dataset(data_dir / "eea" / "eea.nc", chunks=chunks) as eea_ds,
        xr.open_dataset(data_dir / "era5" / "era5.nc", chunks=chunks) as era5_ds,
        xr.open_dataset(cams_dir / "cams_glob_ant.nc", chunks=chunks) as cams_ds,
        xr.open_dataset(data_dir / "satellite_gee" / "satellite_gee.nc", chunks={"station": 128, "time": -1}) as satellite_ds,
        TemporaryDirectory(dir=output_fn.parent) as temp_dir,
    ):
        # Collect all differences before opening the report once for this run.
        reported_rows = []
        merged = merge_sources(eea_ds, era5_ds, cams_ds, satellite_ds, reported_rows=reported_rows)
        report_geocube_differences(eea_ds, data_dir / "geocubes", reported_rows=reported_rows, use_single_year=use_single_year)
        if reported_rows:
            with coordinate_misalignment_report_fn.open("w", encoding="utf-8", newline="") as report:
                writer = csv.writer(report)
                writer.writerow(["coordinate", "present_in", "missing_from", "shared_count", "difference_count", "labels"])
                writer.writerows(reported_rows)
            print(f"Warning: Coordinate misalignments were found. See {coordinate_misalignment_report_fn}.")

        # Derive temporal features and merge with the existing dataset
        temporal_features = compute_temporal_features(merged)
        merged = xr.merge([merged, temporal_features], join="exact", compat="no_conflicts")

        # Save to disk and publish only after all lazy computations and the NetCDF write have completed
        temp_out_fn = Path(temp_dir) / "merged.nc"
        print(f"Saving temporary results to {output_fn}")
        save_dataset(merged, temp_out_fn)
        temp_out_fn.replace(output_fn)

    print(f"Wrote {output_fn}")

if __name__ == "__main__":
    main()

