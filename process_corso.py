#!/usr/bin/env python3

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.geometry import Polygon

from shared import estimate_eta, polygon_to_bbox, read_config, read_station_locations, streetscale_raster, subselect_raster_at_center

SCRIPT_DIR = Path(__file__).parent

def rasterize_emissions(points, grid_lon, grid_lat, variables):
    """
    Sum annual point-source emissions in each cell of a station's grid.
    """

    # Convert pixel centers to edges, then select points within the raster.
    half_lon = (grid_lon[-1] - grid_lon[0]) / (2 * (len(grid_lon) - 1))
    half_lat = (grid_lat[-1] - grid_lat[0]) / (2 * (len(grid_lat) - 1))
    lon_edges = np.r_[grid_lon - half_lon, grid_lon[-1] + half_lon]
    lat_edges = np.r_[grid_lat - half_lat, grid_lat[-1] + half_lat]
    lon = points.longitude.values
    lat = points.latitude.values
    inside = (lon >= lon_edges[0]) & (lon <= lon_edges[-1]) & (lat >= lat_edges[0]) & (lat <= lat_edges[-1])

    # Sum source emissions per pixel. Cells without reported sources stay zero.
    data_vars = {}
    for variable in variables:
        values, _, _ = np.histogram2d(
            lat[inside], lon[inside], bins=(lat_edges, lon_edges), weights=points[variable].values[inside],
        )
        data_vars[variable] = (("latitude", "longitude"), values, points[variable].attrs)

    # Preserve the source year and attach the shared pixel-center coordinates.
    coords = {
        "latitude": ("latitude", grid_lat, points.latitude.attrs),
        "longitude": ("longitude", grid_lon, points.longitude.attrs),
    }
    return xr.Dataset(data_vars, coords=coords, attrs=points.attrs)

def main():
    """
    Crop the CORSO 2021 point-source emissions catalogue to the project polygon.
    Save the point catalogue and a rasterized NetCDF for each EEA station.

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
    corso_dir = data_dir / "corso"

    # determine input / output filepaths
    input_fn = data_dir / "corso" / cfg["corso"]["filename"]
    out_fn = corso_dir / "corso.nc"
    raster_dir = corso_dir / "rasterized"
    corso_dir.mkdir(parents=True, exist_ok=True)
    raster_dir.mkdir(parents=True, exist_ok=True)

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
    variable_names = {variable: variable.removesuffix("_kty") for variable in variables}
    ds = ds.rename(variable_names)
    ds["longitude"].attrs["units"] = "degrees_east"
    ds["latitude"].attrs["units"] = "degrees_north"
    ds.attrs.update(year=2021, source=input_fn.name)

    # save the cropped point catalogue
    print(f"Writing {out_fn} ({len(rows)} point sources)")
    ds.to_netcdf(out_fn)

    # rasterize to the streetscale grid for each EEA station
    resolution = cfg["raster"]["resolution"]
    extent = cfg["raster"]["extent"]
    grid = streetscale_raster(polygon_to_bbox(cfg["spatial_polygon"]), resolution)
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")

    raster_variables = list(variable_names.values())
    encoding = {variable: {"zlib": True, "complevel": 4} for variable in raster_variables}

    # write one raster per station through a temporary file
    started = monotonic()
    locations = zip(stations, latitudes.values, longitudes.values)
    for completed, (station, lat, lon) in enumerate(locations, start=1):

        grid_lon, grid_lat = subselect_raster_at_center(grid, lon, lat, extent)
        station_raster = rasterize_emissions(ds, grid_lon[0, :], grid_lat[:, 0], raster_variables)
        station_out_fn = raster_dir / f"{station}.nc"

        with TemporaryDirectory(dir=raster_dir) as temp_dir:
            partial_fn = Path(temp_dir) / station_out_fn.name
            station_raster.to_netcdf(partial_fn, engine="netcdf4", encoding=encoding)
            partial_fn.replace(station_out_fn)

        print(f"ETA {estimate_eta(started, completed, len(stations))} | [{completed}/{len(stations)}] {station_out_fn}", flush=True)


if __name__ == "__main__":
    main()
