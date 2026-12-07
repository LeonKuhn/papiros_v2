"""Collection of shared functions shared across modules."""

import tomllib
from datetime import timedelta
from time import monotonic

import numpy as np
import xarray as xr


def read_station_locations(eea_nc_fn):
    """
    Load station IDs and paired coordinates in their stored order.
    `eea_nc_fn`: output file craeted by concat_eea.py
    """

    with xr.open_dataset(eea_nc_fn) as ds:
        stations = ds["station"].values.tolist()
        latitudes = ds["latitude"].reset_coords(drop=True).load()
        longitudes = ds["longitude"].reset_coords(drop=True).load()

    return stations, latitudes, longitudes


def estimate_eta(started, completed, total):
    """
    Estimate remaining time of a task, based on its starting time (a time.monotonic object), the number of completed steps, and number of total steps.
    """

    if completed == 0:
        return "--:--:--"
    remaining = (monotonic() - started) / completed * (total - completed)
    return str(timedelta(seconds=int(remaining)))


def read_config(fn):
    """
    Read a PAPIROS config file and run several assertions to ensure its validity.
    PAPIROS uses the TOML langauge for its configuration files.
    """

    with open(fn, mode="rb") as source:
        cfg = tomllib.load(source)

    # run assertions to ensure a valid configuration
    # date boundaries
    assert cfg["date_start"] < cfg["date_end"], "date_start must be earlier than date_end"

    # EEA pollutants
    assert cfg["eea"]["pollutants"], "pollutants must not be empty"

    # spatial polygon
    polygon = cfg["spatial_polygon"]
    assert isinstance(polygon, (list, tuple)) and len(polygon) >= 4, \
        "spatial_polygon must have at least three vertices plus the repeated closing vertex"

    assert all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in polygon), \
        "spatial_polygon longitude must be within [-180, 180] and latitude within [-90, 90]"

    assert polygon[-1] == polygon[0], "spatial_polygon must be closed"

    return cfg


def polygon_to_bbox(polygon):
    """
    Return the smallest bbox containing the polygon as (lon_min, lat_min, lon_max, lat_max).
    """

    # Find the coordinate extremes across all polygon vertices.
    longitudes, latitudes = zip(*polygon)
    return min(longitudes), min(latitudes), max(longitudes), max(latitudes)


def streetscale_raster(bbox, resolution):
    """
    For a given bbox (lon_min, lat_min, lon_max, lat_max) and resolution (in degrees),
    return the lat/lon coordinate grids as separate 1D arrays.
    """

    lon_min, lat_min, lon_max, lat_max = bbox

    lons = np.arange(lon_min, lon_max + resolution / 2, resolution)
    lats = np.arange(lat_min, lat_max + resolution / 2, resolution)

    lon, lat = np.meshgrid(lons, lats, sparse=True)

    return lon, lat


def subselect_raster_at_center(raster, center_lon, center_lat, raster_extent):
    """
    Returns the 2D coordinate arrays of a window of extent `raster_extent` within the streetscale raster
    centered around `center_lon` and `center_lat`
    """

    # Find the coordinate indices inside the centered bounds.
    half_extent = raster_extent / 2
    raster_lon, raster_lat = raster
    lon_axis, lat_axis = raster_lon[0], raster_lat[:, 0]
    lon_start = lon_axis.searchsorted(center_lon - half_extent)
    lon_stop = lon_axis.searchsorted(center_lon + half_extent, side="right")
    lat_start = lat_axis.searchsorted(center_lat - half_extent)
    lat_stop = lat_axis.searchsorted(center_lat + half_extent, side="right")

    # Return the selected axes as a 2D grid.
    return np.meshgrid(lon_axis[lon_start:lon_stop], lat_axis[lat_start:lat_stop], copy=False)




