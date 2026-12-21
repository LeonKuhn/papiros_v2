"""Collection of shared functions shared across modules."""

import tomllib
from datetime import timedelta
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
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


def read_inference_config(fn):
    """
    Read a PAPIROS inference config file and run several assertions to ensure its validity.
    PAPIROS uses the TOML language for its configuration files.
    """

    with open(fn, mode="rb") as source:
        cfg = tomllib.load(source)

    # run assertions to ensure a valid configuration
    # date boundaries (a single day is also valid)
    assert cfg["date_start"] <= cfg["date_end"], "date_start must be on or before date_end"

    # months and UTC hours; both accept either a list, or a single number
    for name, first, last in (("months", 1, 12), ("hours", 0, 23)):

        # read values from config, or use default values `first` and `last`
        values = cfg.get(name, list(range(first, last + 1)))

        # if the config used a single number turn it into a single-entry list
        if isinstance(values, int):
            values = [values]

        assert isinstance(values, list) and values and all(type(v) is int and first <= v <= last for v in values), \
            f"{name} must contain integers between {first} and {last}"

        cfg[name] = values

    # spatial bounding box
    bbox = cfg["bbox"]
    assert isinstance(bbox, (list, tuple)) and len(bbox) == 4, "bbox must contain [west, south, east, north]"

    west, south, east, north = bbox
    assert -180 <= west < east <= 180, "bbox longitude must increase from west to east within [-180, 180]"
    assert -90 <= south < north <= 90, "bbox latitude must increase from south to north within [-90, 90]"

    # domain name
    domain = cfg["domain"]
    assert domain not in ("", "..") and Path(domain).name == domain, "domain must be a single folder name"

    # resolve the training config relative to the inference config
    with open(Path(fn).parent / cfg["training_data_config"], mode="rb") as source:
        training_data_cfg = tomllib.load(source)

    # reuse local OSM, OSMlanduse, CORSO and CAMS files from training data generation
    cfg["training_data_dir"] = Path(training_data_cfg.get("data_dir") or Path(__file__).parent / "data")

    # use the same options for each dataset as during training data generation
    cfg["raster"] = training_data_cfg["raster"]
    cfg["osmlu"] = training_data_cfg["osmlu"]
    cfg["corso"] = training_data_cfg["corso"]

    # use the same street groups but choose the OSM year in the inference config
    osm = cfg.setdefault("osm", {})
    osm["street_groups"] = training_data_cfg["osm"]["street_groups"]
    if "use_single_year" in osm:
        assert type(osm["use_single_year"]) is int and 1000 <= osm["use_single_year"] <= 9999, "Expected a four-digit year for 'use_single_year'"

    cfg["era5"] = training_data_cfg["era5"]
    cfg["cams_glob_ant"] = training_data_cfg["cams_glob_ant"]
    cfg["satellite_gee"] = training_data_cfg["satellite_gee"]
    cfg["satellite_filters"] = training_data_cfg["satellite_filters"]

    return cfg


def requested_hours(cfg):
    """
    Return the selected UTC hours, including both boundary days.
    """

    date_start = cfg["date_start"]
    date_end = cfg["date_end"]

    # include every hour of the last day
    hours = pd.date_range(date_start, pd.Timestamp(date_end) + pd.Timedelta(days=1), freq="h", inclusive="left")

    # the inference config also selects months and hours of the day
    if "months" in cfg:
        hours = hours[hours.month.isin(cfg["months"]) & hours.hour.isin(cfg["hours"])]
        if hours.empty:
            raise ValueError("The selected months do not overlap the requested date range")

    return hours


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




