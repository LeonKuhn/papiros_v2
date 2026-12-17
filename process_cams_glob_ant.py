#!/usr/bin/env python3

import argparse
import warnings
from pathlib import Path
from zipfile import ZipFile

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask.array import PerformanceWarning
from dask.diagnostics import ProgressBar

from shared import read_station_locations, read_config

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760

# `SECTOR_NAMES` is used to supply easily readable metadata in the output
SECTOR_NAMES = {
    "sum": "All sectors",
    "tro": "Road transport",
    "tnr": "Off-road transport",
    "shp": "Shipping",
    "ags": "Agricultural soils",
    "agl": "Livestock",
    "awb": "Agricultural waste burning",
    "ind": "Industry",
    "ref": "Oil refineries and transformation industry",
    "ene": "Power generation",
    "fef": "Fugitive emissions",
    "res": "Residential",
    "com": "Commercial",
    "slv": "Solvents",
    "swd": "Waste and wastewater",
}


def emission_long_name(species, sectors):
    """
    Format the NetCDF long name from the ADS species and its sector codes.
    """
    species_name = "Non-methane volatile organic compounds" if species == "non_methane_vocs" else species.replace("_", " ").capitalize()
    sector_list = ", ".join(SECTOR_NAMES[code].lower() for code in sectors)
    return f"{species_name} ({sector_list})"


def expand_to_hourly_grid(cams_ds, hours):
    """
    Repeat each monthly value for all hours of that month, preserving missing months.
    """

    # Map each hour to its calendar month, including partial months at either end.
    months = hours.to_period("M").to_timestamp()
    unique_months = months.unique()
    monthly = cams_ds.reindex(time=unique_months).transpose("station", "time").chunk(station=128, time=-1)

    # Chunk the index so Dask expands one block of hours at a time.
    month_index = da.from_array(unique_months.get_indexer(months), chunks=CHUNK_HOURS)
    hourly = xr.Dataset(coords={"station": monthly.station, "time": hours})
    for name, data in monthly.data_vars.items():
        hourly[name] = (("station", "time"), da.take(data.data, month_index, axis=1), data.attrs)

    return hourly


def main():
    """
    Group monthly CAMS-GLOB-ANT emissions and expand them to hourly station series.
    See https://ads.atmosphere.copernicus.eu/datasets/cams-global-emission-inventories?tab=download
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # determine the time range to be processed
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]
    years = range(date_start.year, date_end.year + 1)

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    cams_ga_dir = data_dir / "cams_glob_ant"

    # extract emission variables and CAMS-GLOB-ANT version
    variables = cfg["cams_glob_ant"]["variables"]
    version_dir = cams_ga_dir / f"v{cfg['cams_glob_ant']['version']}"

    # unzip the downloaded emission files
    for variable in variables:
        archive_path = version_dir / f"{variable}.zip"
        output_dir = version_dir / variable

        with ZipFile(archive_path) as archive:
            for member in archive.infolist():
                member_path = output_dir / member.filename
                if not member_path.exists():
                    print(f"Extracting {member_path}")
                    archive.extract(member, output_dir)
                else:
                    print(f"Using extracted {member_path}")

    # select all datafiles based on the selection of variables, date_start, and date_end
    filenames = [version_dir / variable / f"CAMS-GLOB-ANT_v{cfg['cams_glob_ant']['version']}_{variable.replace('_', '-')}_{year}.nc" for variable in variables for year in years]

    # use station coordinates from the merged EEA dataset
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")

    def preprocess(ds):
        """
        Preprocessing function for open_mfdataset.
        Decodes monthly timestamps, crops to smallest domain containing all stations, and selects at the station coordinates.
        """

        # decode monthly timestamps
        origin = pd.Timestamp(ds.time.attrs["units"].split(" since ", 1)[1])
        times = [origin + pd.DateOffset(months=month) for month in ds.time.values]
        ds = ds.assign_coords(time=times)

        ds = ds.sel(
            time=
                (ds.time >= np.datetime64(date_start.replace(day=1))) &
                (ds.time <= np.datetime64(date_end))
        )

        # crop to smallest domain countaining all stations
        lat_bounds = ds.indexes["lat"].get_indexer([latitudes.min().item(), latitudes.max().item()], method="nearest")
        lon_bounds = ds.indexes["lon"].get_indexer([longitudes.min().item(), longitudes.max().item()], method="nearest")

        # select at station locations
        ds = ds.isel(lat=slice(lat_bounds.min(), lat_bounds.max() + 1), lon=slice(lon_bounds.min(), lon_bounds.max() + 1))
        ds = ds.sel(lat=latitudes, lon=longitudes, method="nearest")

        # Stacking removes dataset attributes, so retain the original units explicitly.
        species = Path(ds.encoding["source"]).parent.name
        emissions = ds.to_array(dim="sector", name=species)
        emissions.attrs["units"] = ds["sum"].attrs["units"]
        return emissions.to_dataset().sortby("sector")

    print("Building lazy multifile dataset")

    # Mute a common, but harmless warning:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Increasing number of chunks by factor of \d+$", category=PerformanceWarning)
        source = xr.open_mfdataset(filenames, preprocess=preprocess, decode_times=False, combine="by_coords", data_vars="all", coords="minimal", compat="override", join="outer")

    # Sum after alignment because some species lack individual sectors.
    grouped = {}
    for species, groups in variables.items():
        for sectors in groups:
            group = "_".join(sectors)
            values = source[species].sel(sector=sectors).sum("sector", min_count=1, keep_attrs=True)
            grouped[f"{species}_{group}"] = values.assign_attrs(
                long_name=emission_long_name(species, sectors), sector_group=group, component_sectors=" ".join(sectors)
            )

    # Include every hour through 23:00 on the final configured day.
    hours = pd.date_range(date_start, pd.Timestamp(date_end) + pd.Timedelta(days=1), freq="h", inclusive="left")
    ds = expand_to_hourly_grid(xr.Dataset(grouped), hours)

    # Match the hourly chunk layout used during assembly.
    output_fn = version_dir / "cams_glob_ant.nc"
    temporary_fn = output_fn.with_suffix(".nc.part")
    encoding = {name: {"zlib": True, "complevel": 1, "chunksizes": (1, min(CHUNK_HOURS, ds.sizes["time"]))} for name in ds.data_vars}
    print(f"Writing {output_fn}")
    try:
        with ProgressBar():
            ds.to_netcdf(temporary_fn, mode="w", encoding=encoding)
        temporary_fn.replace(output_fn)
    finally:
        source.close()
        temporary_fn.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
