#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

from shared import read_config

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760  # Hours per chunk; use None for the full time series.


def relative_humidity(t2m, d2m):
    """
    Calculate "relative humidity over liquid water" (rh) using the Magnus formula
    with air and dew point temperatures in kelvin.
    """
    # The common prefactor cancels in the ratio of Magnus saturation vapour pressures.
    def magnus_exponent(temperature):
        return 17.67 * (temperature - 273.15) / (temperature - 29.65)

    rh = 100 * np.exp(magnus_exponent(d2m) - magnus_exponent(t2m))
    return rh.astype("float32", keep_attrs=False).assign_attrs(units="%", long_name="2 metre relative humidity")


def main():
    """
    Merge downloaded ERA5 variables into a joint NetCDF file.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # collect downloaded files from the dataset subdirectories
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    era5_dir = data_dir / "era5"
    files = sorted(era5_dir.glob("*/*.nc"))
    if not files:
        raise SystemExit(f"No downloaded NetCDF files found in {era5_dir}")

    process_era5(files, era5_dir / "era5.nc")


def process_era5(files, output_fn):
    """
    Merge ERA5 variables stored within `files` into a combined dataset.

    During training data generation, a single combined file `era5.nc` with all variables is produced.
    During inference data generation, the variables are split into `era5_single_level.nc` and `era5_land.nc` due to the different horizontal grids.
    """

    def preprocess(ds):
        """
        We must drop current latitude/longitude coordinates, as they represent the coordinates of selection, not the exact station coordinates.
        They may therefore also differ between ERA5 and ERA5-Land
        """
        if "station" in ds.dims:
            return ds.drop_vars([name for name in ("latitude", "longitude") if name in ds.coords])
        return ds

    # write to a temporary file and rename only after completion
    temporary_fn = output_fn.with_suffix(".nc.part")

    try:
        # merge variables, requiring matchint coordinates
        with xr.open_mfdataset(
                files,
                combine="nested", concat_dim=None,
                join="exact",
                compat="no_conflicts",
                combine_attrs="drop_conflicts",
                preprocess=preprocess,
                chunks={"station": 64, "time": CHUNK_HOURS if CHUNK_HOURS is not None else -1}) as merged:

            # Use compact unit exponents (e.g. m s-1 instead of m s**-1)
            for variable in merged.data_vars.values():
                if "units" in variable.attrs:
                    variable.attrs["units"] = variable.attrs["units"].replace("**", "")

            # Derive humidity when both temperatures are available.
            if "t2m" in merged and "d2m" in merged:
                merged["rh2m"] = relative_humidity(merged.t2m, merged.d2m)

            # store one station (training data) or the entire inference grid per time chunk
            hours = merged.sizes["time"]
            chunk_hours = hours if CHUNK_HOURS is None else min(CHUNK_HOURS, hours)
            if "station" in merged.dims:
                merged = merged.transpose("station", "time")
                chunks = (1, chunk_hours)
            else:
                merged = merged.transpose("time", "latitude", "longitude")
                chunks = (chunk_hours, merged.sizes["latitude"], merged.sizes["longitude"])
            encoding = {name: {"chunksizes": chunks, "zlib": True, "complevel": 1} for name in merged.data_vars}

            # write as merged file
            print(f"Merging {len(files)} files into {output_fn}")
            with ProgressBar():
                merged.to_netcdf(temporary_fn, mode="w", encoding=encoding)

        temporary_fn.replace(output_fn)

    finally:
        # remove any temporary output after an error or interruption
        temporary_fn.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
