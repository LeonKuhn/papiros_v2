#!/usr/bin/env python3

import argparse
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import dask.array as da
import pandas as pd
import xarray as xr
from dask.array import PerformanceWarning
from dask.diagnostics import ProgressBar

from download_cams_glob_ant import inventory_files
from shared import read_station_locations, read_config, requested_hours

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
    monthly = cams_ds.reindex(time=unique_months)

    # keep either 128 stations (training data generatino) or the entire inference grid in a spatial chunk
    if "station" in monthly.dims:
        monthly = monthly.transpose("station", "time").chunk(station=128, time=-1)
    else:
        monthly = monthly.transpose("time", "latitude", "longitude").chunk(time=-1, latitude=-1, longitude=-1)

    # Chunk the index so Dask expands one block of hours at a time.
    month_index = da.from_array(unique_months.get_indexer(months), chunks=CHUNK_HOURS)
    hourly = monthly.coords.to_dataset().drop_vars("time").assign_coords(time=hours)
    for name, data in monthly.data_vars.items():
        hourly[name] = (data.dims, da.take(data.data, month_index, axis=data.get_axis_num("time")), data.attrs)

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

    # read the station locations in the same order as the EEA data
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    station_locations = read_station_locations(data_dir / "eea" / "eea.nc")

    process_cams_glob_ant(cfg, data_dir, data_dir, station_locations=station_locations)


def process_cams_glob_ant(cfg, data_dir, output_dir, *, station_locations=None, bbox=None):
    """
    Group monthly emissions and select the requested hours at stations or on the native grid.
    """

    # determine the directory corresponding to the selected version of the CAMS-GLOB-ANT dataset
    version = f"v{cfg['cams_glob_ant']['version']}"
    version_dir = data_dir / "cams_glob_ant" / version
    variables = cfg["cams_glob_ant"]["variables"]

    # Determine temporal range based on config
    hours = requested_hours(cfg)
    months = hours.to_period("M").unique().to_timestamp()

    # only publish an annual file once extraction has finished
    filenames = []
    for variable in variables:
        files = inventory_files(version_dir, variable, hours.year.unique())
        for path, archive_path in files.values():
            if not path.is_file() and archive_path is not None:
                print(f"Extracting {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with ZipFile(archive_path) as archive, TemporaryDirectory(dir=path.parent) as tmp:
                    extracted = archive.extract(path.name, tmp)
                    Path(extracted).replace(path)
            filenames.append(path)

    # crop to the station bounds (training data) or the requested inference domain
    if station_locations is not None:
        _, latitudes, longitudes = station_locations
        west, east = longitudes.min().item(), longitudes.max().item()
        south, north = latitudes.min().item(), latitudes.max().item()
    else:
        west, south, east, north = bbox

    def preprocess(ds):
        """
        Decode the monthly timestamps and select the required grid cells.
        """

        # decode monthly timestamps
        origin = pd.Timestamp(ds.time.attrs["units"].split(" since ", 1)[1])
        times = [origin + pd.DateOffset(months=month) for month in ds.time.values]
        ds = ds.assign_coords(time=times)

        ds = ds.sel(time=ds.time.isin(months))

        # include the nearest grid points even when their centres lie outside the bbox
        lat_bounds = ds.indexes["lat"].get_indexer([south, north], method="nearest")
        lon_bounds = ds.indexes["lon"].get_indexer([west, east], method="nearest")
        ds = ds.isel(lat=slice(lat_bounds.min(), lat_bounds.max() + 1), lon=slice(lon_bounds.min(), lon_bounds.max() + 1))

        # during inference: rename geographic coordinates to "latitude" and "longitude"
        # Not required during training data generation, as there we have dimension `station`instead
        if station_locations is not None:
            ds = ds.sel(lat=latitudes, lon=longitudes, method="nearest")
        else:
            ds = ds.rename({"lat": "latitude", "lon": "longitude"})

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

    # repeat each monthly value only for the requested hours
    ds = expand_to_hourly_grid(xr.Dataset(grouped), hours)
    chunk_hours = min(CHUNK_HOURS, len(hours))
    if station_locations is not None:
        chunks = (1, chunk_hours)
    else:
        ds.attrs["requested_bbox"] = bbox
        chunks = (chunk_hours, ds.sizes["latitude"], ds.sizes["longitude"])

    # Write output
    output_fn = output_dir / "cams_glob_ant" / version / "cams_glob_ant.nc"
    output_fn.parent.mkdir(parents=True, exist_ok=True)
    temporary_fn = output_fn.with_suffix(".nc.part")
    encoding = {name: {"zlib": True, "complevel": 1, "chunksizes": chunks} for name in ds.data_vars}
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
