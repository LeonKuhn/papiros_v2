#!/usr/bin/env python3

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import shapely
import xarray as xr
from shapely.geometry import Polygon

from shared import read_config

SCRIPT_DIR = Path(__file__).parent

def main():
    """
    Crop the CORSO 2021 point-source emissions catalogue to the project polygon.
    Save results as a joint NetCDF-4 file.

    Expects input data as a .csv file, obtained from
    https://zenodo.org/records/17206511?utm_source=chatgpt.com
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    args = parser.parse_args()
    cfg = read_config(args.config)

    # determine the data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # determine input / output filepaths
    input_fn = data_dir / "corso" / cfg["corso"]["filename"]
    out_fn = data_dir / "corso" / "corso.nc"

    # which variables to extract
    variables = cfg["corso"]["variables"]

    # read annual emissions
    columns = ["plant_name", "longitude", "latitude", *variables]
    catalogue = pd.read_csv(input_fn, sep=";", usecols=columns)

    # drop rows whose requested emissions are all zero.
    catalogue = catalogue.loc[~catalogue[variables].eq(0).all(axis=1)]

    # keep sources inside the spatial polygon at their original coordinates.
    polygon = Polygon(cfg["spatial_polygon"])
    shapely.prepare(polygon)
    inside = shapely.intersects_xy(polygon, catalogue["longitude"], catalogue["latitude"])
    rows = catalogue.loc[inside]

    # build xarray dataset
    ds = xr.Dataset.from_dataframe(rows).set_coords(("longitude", "latitude"))

    # strip the unit suffix and record metadata
    for variable in variables:
        ds[variable].attrs["units"] = "kt/year"
    ds = ds.rename({variable: variable.removesuffix("_kty") for variable in variables})
    ds["longitude"].attrs["units"] = "degrees_east"
    ds["latitude"].attrs["units"] = "degrees_north"
    ds.attrs.update(year=2021, source=input_fn.name)

    # save the final results
    print(f"Writing {out_fn} ({len(rows)} point sources)")
    ds.to_netcdf(out_fn)


if __name__ == "__main__":
    main()
