"""Collection of shared functions shared across modules."""

from datetime import timedelta
from time import monotonic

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
