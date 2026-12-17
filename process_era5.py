#!/usr/bin/env python3

import argparse
from pathlib import Path

import xarray as xr
from dask.diagnostics import ProgressBar

from shared import read_config

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760  # Hours per chunk; use None for the full time series.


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

    # write to a temporary file and rename only after completion
    output_fn = era5_dir / "era5.nc"
    temporary_fn = output_fn.with_suffix(".nc.part")

    try:
        def preprocess(ds):
            """
            We must drop current latitude/longitude coordinates, as they represent the coordinates of selection, not the exact station coordinates.
            They may therefore also differ between ERA5 and ERA5-Land
            """
            return ds.drop_vars([name for name in ("latitude", "longitude") if name in ds.coords])

        # open files, require matching station and time indcies
        with xr.open_mfdataset(
                files,
                combine="by_coords",
                join="exact",
                compat="no_conflicts",
                combine_attrs="drop_conflicts",
                preprocess=preprocess,
                chunks={"station": 64, "time": CHUNK_HOURS if CHUNK_HOURS is not None else -1}) as merged:

            # Use compact unit exponents (e.g. m s-1 instead of m s**-1)
            for variable in merged.data_vars.values():
                if "units" in variable.attrs:
                    variable.attrs["units"] = variable.attrs["units"].replace("**", "")

            # store chunks of one station and the selected number of hours, as in EEA
            merged = merged.transpose("station", "time")
            hours = merged.sizes["time"]
            encoding = {name: {"chunksizes": (1, hours if CHUNK_HOURS is None else min(CHUNK_HOURS, hours)), "zlib": True, "complevel": 1} for name in merged.data_vars}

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
