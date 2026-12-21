#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar

from shared import read_station_locations, read_config

SCRIPT_DIR = Path(__file__).parent
CHUNKS = "geo"  # "geo" optimises time-series access; "time" optimises spatial access.

SINGLE_LEVEL_STORE_URLS = [
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-003/arco/reanalysis_era5_single_levels/wav/{CHUNKS}Chunked.zarr"
]

LAND_STORE_URLS = [
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-007/arco/reanalysis_era5_land/sfc-2m-temperature/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-009/arco/reanalysis_era5_land/sfc-pressure-precipitation/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-008/arco/reanalysis_era5_land/sfc-wind/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-010/arco/reanalysis_era5_land/sfc-radiation-heat/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-043/arco/reanalysis_era5_land/sfc-skin-temperature/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-005/arco/reanalysis_era5_land/sfc-soil-water/{CHUNKS}Chunked.zarr",
    f"https://arco.datastores.ecmwf.int/cadl-arco-geo-030/arco/reanalysis_era5_land/sfc-snow/{CHUNKS}Chunked.zarr"
]


def main():
    """
    Download hourly ERA5 variables at the indexed EEA station locations.

    Use the station locations and order from data/eea/eea.nc.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # use the station locations and order from the merged EEA dataset
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    station_locations = read_station_locations(data_dir / "eea" / "eea.nc")

    # call the download function
    download_era5(cfg, data_dir, station_locations=station_locations)


def select_at_stations(ds, station_locations):
    """
    Select the nearest grid point for each station in the given order.
    (Used for downloading ERA5 data at monitoring stations)
    """

    _, latitudes, longitudes = station_locations
    return ds.sel(latitude=latitudes, longitude=longitudes, method="nearest")


def select_bbox(ds, bbox):
    """
    Select all grid cells needed for nearest-neighbour sampling inside the bbox.
    (Used for downloading ERA5 data for inference)
    """

    # the nearest cell may have its centre outside the bbox
    west, south, east, north = bbox
    lat = ds.indexes["latitude"].get_indexer([south, north], method="nearest")
    lon = ds.indexes["longitude"].get_indexer([west, east], method="nearest")

    # include both ends, also when latitude runs from north to south
    selected = ds.isel(latitude=slice(lat.min(), lat.max() + 1), longitude=slice(lon.min(), lon.max() + 1))
    return selected.assign_attrs(requested_bbox=bbox)


def matches_request(ds, date_range, station_locations, bbox):
    """
    Helper function that checks whether an existing file already covers the requested locations and hours.
    """

    # station files may cover a longer period, but the station order must match
    if station_locations is not None:
        stations, _, _ = station_locations
        return ds.indexes["station"].equals(pd.Index(stations)) and date_range.isin(ds.indexes["time"]).all()

    # for inference, reuse files only for the same bbox and dates
    return np.array_equal(ds.attrs.get("requested_bbox"), bbox) and ds.indexes["time"].equals(date_range)


def download_era5(cfg, data_dir, *, station_locations=None, bbox=None):
    """
    Download one NetCDF file per variable, grouped by dataset.
    Pass either station_locations from read_station_locations() or a bbox (west, south, east, north).
    `station_locations` and `bbox` are mutually exclusive – If one is set, the other must be None.
    """

    # `station_locations` and `bbox` are mutually exclusive, but one must be set
    if (station_locations is None) == (bbox is None):
        raise ValueError("Provide either station_locations or bbox, but not both.")

    # read the CDS API key from CDSAPI_RC or the default ~/.cdsapirc
    cdsapirc_path = Path(os.environ.get("CDSAPI_RC", "~/.cdsapirc")).expanduser()
    if not cdsapirc_path.is_file():
        raise SystemExit(
            f"CDS credentials file not found: {cdsapirc_path}\n"
            "Create ~/.cdsapirc with your CDS API credentials, or set CDSAPI_RC to an existing credentials file.\n"
            "See https://cds.climate.copernicus.eu/how-to-api"
        )
    api_key = cdsapi.api.read_config(cdsapirc_path)["key"]

    # define the requested hourly time range, including both boundary days
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]

    # convert to an hourly date_range, including every hour of the last day
    date_range = pd.date_range(date_start, pd.Timestamp(date_end) + pd.Timedelta(days=1), freq="h", inclusive="left")

    # for inference, keep only the requested months and UTC hours
    if bbox is not None:
        date_range = date_range[date_range.month.isin(cfg["months"]) & date_range.hour.isin(cfg["hours"])]
        if date_range.empty:
            raise ValueError("The selected months do not overlap the requested date range")

    # iterate over the datasets
    for dataset_name, store_urls in (
            ("single_level", SINGLE_LEVEL_STORE_URLS),
            ("land", LAND_STORE_URLS)
        ):

        print(f"{dataset_name} variables")

        # create a separate output directory for each dataset
        requested_vars = cfg["era5"][f"{dataset_name}_variables"]
        output_dir = data_dir / "era5" / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)

        found = set()  # keep track of variables that were found (to identify missing variables later)

        # iterate over the requested variables
        for i, var in enumerate(requested_vars, start=1):
            print(f"  {var}:", end=" ")
            output_fn = output_dir / f"{var}.nc"

            # check if downloaded file already exists and is valid
            if output_fn.exists():
                try:
                    with xr.open_dataset(output_fn) as ds:
                        is_complete = var in ds.data_vars and matches_request(ds, date_range, station_locations, bbox)

                except (OSError, ValueError, KeyError):
                    is_complete = False

                if is_complete:
                    print(f"Already exists at {output_fn}")
                    found.add(var)
                else:
                    print("Incomplete or incompatible; downloading again")

            else:
                print("Pending download")
                continue

        # download the variables that are still missing.
        # Since we do not know in which dataset they are stored, we search them sequantially and mark the variable as `stored` once found.
        download_total = len(set(requested_vars) - found)
        download_ct = 1
        for url in store_urls:

            # once all variables were found, break
            if set(requested_vars) == found:
                break

            # open ARCO dataset
            with xr.open_zarr(url, consolidated=True, storage_options={"headers": {"Authorization": f"Bearer {api_key}"}}) as ds:
                variables = [var for var in requested_vars if var in ds.data_vars and var not in found]

                for var in variables:
                    # check coverage before selecting individual hours
                    if not date_range.isin(ds.indexes["time"]).all():
                        raise ValueError(f"{var}: archive does not cover the requested hourly time range")

                    # station downloads cover whole days, inference hours may have gaps
                    if station_locations is not None:
                        ds_sel = ds[[var]].sel(time=slice(date_range[0], date_range[-1]))
                        ds_sel = select_at_stations(ds_sel, station_locations)
                    else:
                        ds_sel = select_bbox(ds[[var]], bbox).sel(time=date_range)

                    # write to a temporary file and rename only after completion
                    output_fn = output_dir / f"{var}.nc"
                    temporary_fn = output_fn.with_suffix(".nc.part")
                    print(f"[{download_ct}/{download_total}] Downloading {var} to {output_fn}")
                    with ProgressBar():
                        ds_sel.to_netcdf(temporary_fn)
                    temporary_fn.replace(output_fn)
                    found.add(var)

                    download_ct += 1

        # report requested variables that were not found in any archive
        missing = set(requested_vars) - found
        if missing:
            raise ValueError(f"{dataset_name} variables not found: {sorted(missing)}")

if __name__ == "__main__":
    main()
