#!/usr/bin/env python3

import argparse
import json
import os
import tomllib
from pathlib import Path

import pandas as pd
import xarray as xr
import yaml
from dask.diagnostics import ProgressBar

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

    Saves one NetCDF file per var, separated by dataset from which the var is obtained.
    Variables are ds_sel at the locations of the EEA monitoring stations within `data/eea/eea.nc`.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()

    with args.config.open("rb") as source:
        cfg = tomllib.load(source)

    # read the CDS API key from CDSAPI_RC or the default ~/.cdsapirc
    cdsapirc_path = Path(os.environ.get("CDSAPI_RC", "~/.cdsapirc")).expanduser()
    if not cdsapirc_path.is_file():
        raise SystemExit(
            f"CDS credentials file not found: {cdsapirc_path}\n"
            "Create ~/.cdsapirc with your CDS API credentials, or set CDSAPI_RC to an existing credentials file.\n"
            "See https://cds.climate.copernicus.eu/how-to-api"
        )
    with cdsapirc_path.open() as credentials_file:
        api_key = yaml.safe_load(credentials_file)["key"]

    # define the requested hourly time range, including both boundary days
    start_date = cfg["time_start"]
    end_date = cfg["time_end"]
    time_range = pd.date_range(start_date, pd.Timestamp(end_date) + pd.Timedelta(days=1), freq="h", inclusive="left")

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # read the station index from the EEA directory
    index_fn = data_dir / "eea" / "index.json"
    with index_fn.open(encoding="utf-8") as source:
        index = json.load(source)["stations"]

    # use the stations present in the merged EEA dataset, in the same order
    with xr.open_dataset(data_dir / "eea" / "eea.nc") as eea_ds:
        stations = eea_ds["station"].values.tolist()

    # pair station latitudes and longitudes on the same station dimension as EEA
    latitudes = xr.DataArray([index[station]["Latitude"] for station in stations], dims="station", coords={"station": stations})
    longitudes = xr.DataArray([index[station]["Longitude"] for station in stations], dims="station", coords={"station": stations})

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
                # if it exists, try to open the file and ensure it also covers the requested time range and all stations in the index
                try:
                    with xr.open_dataset(output_fn) as downloaded_ds:
                        is_complete = (
                                var in downloaded_ds.data_vars and
                                time_range.isin(downloaded_ds.indexes["time"]).all() and
                                downloaded_ds.indexes["station"].equals(pd.Index(stations))
                        )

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
                    # select the requested dates and nearest grid point for each station
                    ds_sel = ds[[var]].sel(time=slice(start_date, end_date))
                    ds_sel = ds_sel.sel(latitude=latitudes, longitude=longitudes, method="nearest")
                    if not time_range.isin(ds_sel.indexes["time"]).all():
                        raise ValueError(f"{var}: archive does not cover the requested hourly time range")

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
