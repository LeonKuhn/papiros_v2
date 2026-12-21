#!/usr/bin/env python3

import argparse
from collections import defaultdict
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask import delayed
from dask.diagnostics import ProgressBar

from matplotlib.figure import Figure

from shared import read_config, requested_hours

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760


def load_variable(product_dir, variable, date_start, date_end):
    """
    Load data from a satellite variable from a specified product.
    Data are stored as monthly NetCDF-4 files, which are concatenated to the full time range
    (date_start – date_end) here.
    """

    # Concatenate observations across monthly files while keeping a single station axis.
    months = pd.period_range(date_start, date_end, freq="M")
    files = [product_dir / f"{variable}_{month}.nc" for month in months]

    # Open dataset with dimensions (observation, station)
    ds = xr.open_mfdataset(files, combine="nested", concat_dim="observation", coords="minimal", join="exact", compat="equals")

    # The first and last files may include days outside the configured range.
    start = np.datetime64(date_start)
    stop = np.datetime64(date_end) + np.timedelta64(1, "D")
    times = ds.scene_start.values
    ds = ds.isel(observation=(times >= start) & (times < stop))
    ds.attrs.update(date_start=date_start.isoformat(), date_end=date_end.isoformat())

    return ds


def apply_modis_scaling(ds, variable):
    """
    Scale the MODIS variables using the documented scaling factors and rename zenith angles resolving their cosines.
    """

    # MODIS stores some variables in scaled form → transform them back to actual scale using `MODIS_SCALES`
    MODIS_SCALES = {
        "cosSZA": 0.0001,
        "cosVZA": 0.0001,
        "Scattering_Angle": 0.01,
        "Glint_Angle": 0.01,
        "Optical_Depth_047": 0.001,
        "Optical_Depth_055": 0.001,
        "AOD_Uncertainty": 0.0001
    }

    # MODIS includes cosines of sensor and solar zenith angles. `MODIS_ANGLES` maps them to standard names.
    MODIS_ANGLES = {"cosSZA": "solar_zenith_angle", "cosVZA": "sensor_zenith_angle"}

    # iterate over all variables that require scaling
    if variable in MODIS_SCALES:
        values = ds[variable]
        scaled = values.astype("float64") * MODIS_SCALES[variable]
        units = "degrees" if variable.endswith("_Angle") else "1"  # will be overwritten for zenith angles below

        # resolve zenith angle cosines
        if variable in MODIS_ANGLES:
            scaled = np.rad2deg(np.arccos(scaled))
            units = "degrees"

        ds[variable] = scaled.assign_attrs({**values.attrs, "units": units})

        # rename resolved zenith angle cosines
        if variable in MODIS_ANGLES:
            ds = ds.rename_vars({variable: MODIS_ANGLES[variable]})

    return ds


def quality_mask(ds, rules):
    """
    Returns a boolean filter for a dataset representing a specific satellite product.
    The mask is based on the filter criteria defined in `config.toml`.
    """

    # The `config.toml` uses a syntax that allows to filter by `min`, `max`, and `allowed` values
    # `matches_criteria` parses these filters into mathematical operations.
    def matches_criteria(values, criteria, passed):
        """
        Return a boolean mask that keeps observations already marked True in `passed`
        only if their values meet all configured criteria. The `min` and `max` bounds
        are inclusive, and `allowed` requires membership in the supplied list.
        """
        for operation, argument in criteria.items():
            if operation == "min":
                passed = passed & (values >= argument)
            elif operation == "max":
                passed = passed & (values <= argument)
            elif operation == "allowed":
                passed = passed & values.isin(argument)
            else:
                raise ValueError(f"Unknown filter operation for {values.name}: {operation}")
        return passed

    # Start with a full valid mask and dynamically set entries to False if a quality rule is violated
    valid = xr.full_like(ds["observation"], True, dtype=bool)

    # Iterate over all defined rules
    for variable, variable_rules in rules.items():
        # e.g. variable="solar_zenith_angle", variable_rules={'max': 75.0}
        # or variable="AOD_QA", variable_rules={'aod_quality': {'allowed': [0]}, 'cloud_mask': {'allowed': [1]}}

        values = ds[variable]
        valid = valid & values.notnull()  # if a rule exists for a variable, the variable must not be NaN

        # AOD_QA gets a special treatment, because it is a bitmask.
        if variable == "AOD_QA":
            # `AOD_QA_BITS` resolves the semantic meaning of each bit-range within the bitmask
            AOD_QA_BITS = {
                "cloud_mask": (0, 2),
                "surface": (3, 4),
                "adjacency": (5, 7),
                "aod_quality": (8, 11),
                "glint": (12, 12),
                "aerosol_model": (13, 14),
            }

            # `values` are the original AOD QA values.
            # `codes` is a copy of it, where missing values are filled in with 0s.
            # the zeros cause no problem, because `valid` is already False, where a value was missing
            codes = values.fillna(0).astype("uint16")

            # Decode and evaluate each configured QA field.
            # By bit-shifting, we read only the portion of the field that corresponds to our variable, e.g. "cloud_mask"
            # Then, we check if the decoded variables meet the user-defined criteria
            for field, criteria in variable_rules.items():
                low, high = AOD_QA_BITS[field]
                width = high - low + 1
                decoded = (codes >> low) & ((1 << width) - 1)
                valid = matches_criteria(decoded, criteria, valid)

        # The else branch processes all other rules, not related to the AOD_QA bitmask
        else:
            valid = matches_criteria(values, variable_rules, valid)

    return valid.rename("valid").compute()


def fill_undefined_cloud_data(ds):
    """
    Fill missing cloud pressures and optical depth with zero for cloud fractions below 0.05.
    The clear-sky threshold of 0.05 is defined here:
    https://sentiwiki.copernicus.eu/__attachments/1673595/S5P-DLR-L2-ATBD-400I%20-%20Sentinel-5P%20TROPOMI%20ATBD%20Clouds%202021%20-%202.3.pdf#page=18
    """

    clear_sky_threshold = 0.05

    # Preserve measured values and leave observations with unknown cloud fraction untouched.
    clear = ds["cloud_fraction"] < clear_sky_threshold
    for name in ("cloud_top_pressure", "cloud_base_pressure", "cloud_optical_depth"):
        values = ds[name]
        ds[name] = values.where(~(clear & values.isnull()), 0).variable

    return ds


def to_station_time_grid(ds):
    """
    Transform the dataset from (observation, station) dimensions to (station, time) dimensions.

    Overlapping observations within the same hourly window are averaged over (including zenith angles!)
    Exception: AOD_QA bitmask, for which the first value is arbitrarily retained.
    """

    # Only the station and time coordinates are needed to identify occupied hourly windows.
    station = ds.station_index.to_numpy()
    midpoint = ds.scene_midtime.to_numpy().astype("datetime64[ns]")
    hour = midpoint.astype("datetime64[h]")

    # Sort by station and hour, preserving input order within each group for AOD_QA.
    order = np.lexsort((hour, station))
    station, hour = station[order], hour[order]
    same_group = (station[1:] == station[:-1]) & (hour[1:] == hour[:-1])
    starts = np.flatnonzero(np.r_[True, ~same_group]) if order.size else order
    counts = np.diff(np.append(starts, order.size))

    # Keep one sparse observation per station-hour and retain the original station table.
    result_ds = ds.drop_dims("observation")
    result_ds = result_ds.assign_coords(station_index=("observation", station[starts]), hour=("observation", hour[starts].astype("datetime64[ns]")))
    result_ds = result_ds.set_index(observation=["station_index", "hour"])

    # Average time offsets within each hour to preserve the precision of the scene midpoints.
    offsets = (midpoint[order] - hour).astype("timedelta64[ns]").astype("int64")
    mean_offset = np.add.reduceat(offsets, starts) / counts
    mean_time = hour[starts] + np.rint(mean_offset).astype("timedelta64[ns]")
    result_ds = result_ds.assign_coords(scene_midtime=("observation", mean_time))

    # Flag (station, time) pairs which will contain averaged data
    result_ds["averaged_from_overlapping_scenes"] = ("observation", counts > 1)

    # Averaging of overlapping observations
    # `starts` are the start indices of each section to average over
    # Averaging based on start indices is provided by the `reduceat` function
    def hourly_mean(values):
        totals = np.add.reduceat(values[order], starts, dtype="float64")
        return (totals / counts).astype(np.result_type(values.dtype, "float32"))

    for name, values in ds.data_vars.items():

        # For AOD_QA, never average, but retain the first bitmask value
        if name == "AOD_QA" or len(starts) == len(order):
            result_ds[name] = values.isel(observation=order[starts]).variable

        # otherwise, compute the mean
        else:
            result_ds[name] = xr.apply_ufunc(
                hourly_mean, values.variable, input_core_dims=[["observation"]], output_core_dims=[["observation"]],
                exclude_dims={"observation"}, keep_attrs=True, dask="parallelized",
                output_dtypes=[np.result_type(values.dtype, "float32")],
                dask_gufunc_kwargs={"output_sizes": {"observation": len(starts)}, "allow_rechunk": True},
            )

    # At this point, the dataset still has (observation, station) dimensions.
    # Below, it is transformed to (station, time) dimensions.
    stop = pd.Timestamp(ds.attrs["date_end"]) + pd.Timedelta(days=1)
    time = pd.date_range(ds.attrs["date_start"], stop, freq="h", inclusive="left")
    grid = ds.drop_dims("observation").assign_coords(time=time)
    shape = (grid.sizes["station"], grid.sizes["time"])

    # A scene starting on the last day can have its midpoint beyond the requested range.
    columns = time.get_indexer(result_ds.hour.values)
    inside = columns >= 0
    indices = (station[starts][inside], columns[inside])

    # Allocate each field only when requested, leaving unobserved station-hours empty
    @delayed
    def populate(values, dtype, missing):
        # `missing` is the default entry indicating missing data, and must be different for different variables.
        data = np.full(shape, missing, dtype=dtype)  # empty array with shape (station, time)
        data[indices] = values[inside]  # insert the available obs
        return data

    result_ds = result_ds.reset_coords("scene_midtime")
    for name, values in result_ds.data_vars.items():
        if name == "scene_midtime":
            dtype, missing = "datetime64[ns]", np.datetime64("NaT", "ns")
        elif name == "averaged_from_overlapping_scenes":
            dtype, missing = bool, False
        else:
            dtype, missing = np.result_type(values.dtype, "float32"), np.nan
        block = populate(values.data, dtype, missing)
        grid[name] = (("station", "time"), da.from_delayed(block, shape=shape, dtype=dtype), values.attrs)

    return grid


def daily_imputation(ds):
    """
    Fill each missing hour from the closest scene midpoint of the same station and day.
    Compare against the centre of each hourly window and prefer the earlier scene on ties.
    """

    def nearest_hours(midpoints):
        """
        Return an array shaped like `midpoints` with the source hour (0–23) for each target hour.
        For each station and UTC day, choose the observation whose midpoint is closest to the
        centre of the target hour (e.g. 12:30 for 12:00–13:00). Ties favour the earlier observation.
        Days without observations map to hour 0, whose missing value keeps the whole day missing.
        """

        # Each row represents one station and one UTC day. Locate its observed hours.
        times = midpoints.reshape(-1, 24)
        day, hour = np.nonzero(~np.isnat(times))
        observed = times[day, hour]
        offsets = (observed - observed.astype("datetime64[D]")).astype("timedelta64[ns]").astype("int64")

        # If multiple same-day observations exist, each hour of the day should be associated with the temporally nearest valid observation
        centres = (np.arange(24) * 60 + 30) * 60_000_000_000
        following = np.flatnonzero(day[1:] == day[:-1]) + 1
        start = np.zeros_like(hour)
        start[following] = np.searchsorted(2 * centres, offsets[following - 1] + offsets[following], side="right")

        # On empty days hour zero is itself missing, so the entire day stays missing.
        source = np.zeros(times.shape, dtype=np.int8)
        source[day, start] = hour
        np.maximum.accumulate(source, axis=1, out=source)

        return source.reshape(midpoints.shape)

    def copy_hours(values, source):
        return np.take_along_axis(values.reshape(-1, 24), source.reshape(-1, 24), axis=1).reshape(values.shape)

    # Determine the source hours for all target hours
    ds = ds.chunk(station=128, time=24 * 31)
    source = xr.apply_ufunc(nearest_hours, ds.scene_midtime, dask="parallelized", output_dtypes=[np.int8])
    filled = ds.copy(deep=False)

    # Copy the source values to the target hours
    for name, values in ds.data_vars.items():
        filled[name] = xr.apply_ufunc(copy_hours, values, source, dask="parallelized", output_dtypes=[values.dtype], keep_attrs=True)

    # Flag station-hours that gained an observation from daily imputation
    filled["obtained_from_daily_imputation"] = ds.scene_midtime.isnull() & filled.scene_midtime.notnull()

    return filled


def monthly_imputation(ds, ds_no_imp):
    """
    Fill days left empty by daily imputation using each station's original observations

    `ds` is the target dataset that will be filled with the imputed values
    `ds_no_imp` is the input dataset, which should be a copy of `ds` BEFORE running daily imputation
    """

    months = []   # fill a list of monthly means dynamically

    for window in ds.resample(time="MS").groups.values():  # MS stands for "Month Start"
        observed = ds_no_imp.isel(time=window)  # the source observations within each month
        filled = ds.isel(time=window).copy(deep=False)  # the target array to be filled
        has_observations = observed.scene_midtime.notnull().any(dim="time")
        is_imputed = filled.scene_midtime.isnull() & has_observations

        # Flag station-hours that gain an observation from monthly imputation
        filled["obtained_from_monthly_imputation"] = is_imputed

        # Average following the same logic as in `daily_imputation`
        for name, values in observed.data_vars.items():
            if name in ("scene_midtime", "AOD_QA", "averaged_from_overlapping_scenes"):
                continue
            mean = values.mean(dim="time", skipna=True)
            filled[name] = filled[name].where(~is_imputed, mean)

        # Retain the target date and use the mean UTC time-o- day of the observed scenes.
        midnight = observed.time.dt.floor("D")
        offsets = (observed.scene_midtime - midnight) / np.timedelta64(1, "ns")
        mean_time = offsets.mean(dim="time", skipna=True).round().astype("timedelta64[ns]")
        filled["scene_midtime"] = filled.scene_midtime.where(~is_imputed, midnight + mean_time)
        months.append(filled)

    return xr.concat(months, dim="time")


def compute_coverage(ds, variables):
    """
    Return the percentage of stations with at least one valid value per UTC day for each variable.
    """

    dates = pd.date_range(ds.attrs["date_start"], ds.attrs["date_end"])
    coverage = xr.Dataset(coords={"date": dates})

    # We need to distinguish between the cases where the input data is still
    # on the (observation, station) grid and when it is on the (station, time) grid.

    # Case 1: (observation, station) grid
    if "observation" in ds.dims:
        # Give each station-day a unique index so repeated observations count only once.
        day = dates.get_indexer(ds.scene_midtime.dt.floor("D").values)
        station_day = ds.station_index.values.astype("int64") * len(dates) + day

        for name in variables:
            # Exclude scene midpoints outside the configured date range.
            occupied = np.unique(station_day[(day >= 0) & ds[name].notnull().values])
            daily = np.bincount(occupied % len(dates), minlength=len(dates))
            coverage[name] = ("date", 100 * daily / ds.sizes["station"])

    # Case 2: (station, time) grid
    else:
        # A station contributes to a day if any of its 24 hourly values is present.
        present = ds[list(variables)].notnull().coarsen(time=24).max()
        daily = present.mean("station").compute()
        for name, fraction in daily.data_vars.items():
            coverage[name] = ("date", 100 * fraction.values)

    return coverage


def plot_coverage(output_dir, coverage):
    """
    Plot daily station coverage for all products in a combined heatmap.
    A separate figure is produced after each processing step.
    """

    # iterate over each processing step and the individual products
    for step_number, (step, products) in enumerate(coverage.items(), start=1):

        # determine variables and timestamps
        vars = {f"{product} / {name}": field for product, data in products.items() for name, field in data.data_vars.items()}
        dates = next(iter(products.values())).indexes["date"]

        # create figure (depends on number of variables)
        fig = Figure(figsize=(14, 2.2 + 0.32 * len(vars)), layout="constrained")
        ax = fig.subplots()
        ax.set_title(f"Daily satellite coverage after {step.replace('_', ' ')}", fontsize=16)

        # plot the heatmap
        image = ax.imshow(np.stack(list(vars.values())), aspect="auto", interpolation="nearest", vmin=0, vmax=100, cmap="RdYlGn")

        # For each variable, also write the average coverage across the full time series
        labels = [f"{name}  ({field.mean('date').item():.1f}%)" for name, field in vars.items()]
        ax.set_yticks(range(len(vars)), labels=labels)

        # Center each x-label at the monthly centers
        months, days = np.unique(dates.strftime("%Y-%m"), return_counts=True)
        edges = np.r_[0, days.cumsum()] - 0.5
        ax.set_xticks(edges[:-1] + days / 2, labels=months, rotation=60, ha="center")

        # plot white vertical lines indicating start/end of months
        for edge in edges[1:-1]:
            ax.axvline(edge, color="white", ls="dotted")
        for boundary in np.cumsum([len(data.data_vars) for data in products.values()])[:-1]:
            ax.axhline(boundary - 0.5, color="white", ls="dotted")

        # add a colorbar
        fig.colorbar(image, ax=ax, label="Coverage (%)")

        figure_path = output_dir / f"{step_number}_satellite_coverage_{step}.png"
        fig.savefig(figure_path)
        print(f"Coverage figure saved to {figure_path.resolve()}")


def satellite_long_name(name):
    """
    Helper function to change a variable's long name to sentence-case.
    """
    words = name.split("_")
    return " ".join(word if word.isupper() else word.capitalize() if i == 0 else word.lower() for i, word in enumerate(words))


def save_product(ds, product, destination, mode):
    """
    Write one product to the combined NetCDF-4 file.
    """

    # Prefix all fields so measurements, timestamps and flags from different products can coexist.
    output = ds.rename_vars({name: f"{product}_{name}" for name in ds.data_vars})
    output.attrs = {key: ds.attrs[key] for key in ("date_start", "date_end")}
    for name in ds.data_vars:
        field = output[f"{product}_{name}"]
        field.attrs.update(product=product, long_name=satellite_long_name(name))
        if field.attrs.get("units") == "1":
            del field.attrs["units"]
        if name != "scene_midtime" and field.dtype != bool:
            field.attrs["variable"] = name

    # store one station (training data) or a full satellite grid (inference) per time chunk
    if "station" in ds.dims:
        output = output.chunk(station=128, time=CHUNK_HOURS)
        chunks = (1, min(CHUNK_HOURS, ds.sizes["time"]))
    else:
        output.attrs.update(requested_bbox=ds.attrs["requested_bbox"], crs=ds.attrs["crs"])
        chunks = (1, *ds.longitude.shape) if "x" in ds.dims else (1, ds.sizes["latitude"], ds.sizes["longitude"])

    encoding = {name: {"zlib": True, "complevel": 1, "chunksizes": chunks} for name in output.data_vars}

    # Encode the hourly grid relative to the first UTC day, keeping scene midpoints at full precision.
    output.time.attrs["timezone"] = "UTC"
    encoding["time"] = {"dtype": "int64", "units": f"hours since {ds.attrs['date_start']} 00:00:00", "calendar": "proleptic_gregorian"}

    # write to disk with progress bar
    with ProgressBar(dt=0.5):
        output.to_netcdf(destination, mode=mode, engine="netcdf4", encoding=encoding)


def process_product(cfg, satellite_dir, instrument, product, date_start, date_end, cl_prefix, coverage=None):
    """
    Filter and impute observations at the given stations or satellite pixel centres.
    """

    product_data = {}  # holds the data from this product's variables
    drop_from_output = []  # dynamically populated list of variables that will be dropped eventually

    # only training needs the station coverage plots
    def record_coverage(step, dataset):
        if coverage is not None:
            coverage[step][product] = compute_coverage(dataset, product_data)

    # Iterate over the product's variables
    for variable in cfg["satellite_gee"][instrument][product]:
        v = variable["name"]
        print(f"{cl_prefix} Loading {v}")

        # dataset with data of the current variable
        ds = load_variable(satellite_dir / product, v, date_start, date_end)

        # MODIS only: apply scaling factors and resolve cosines
        if instrument == "modis":
            ds = apply_modis_scaling(ds, v)

        # Track variables marked with drop = true in the `config.toml`
        name, = ds.data_vars
        product_data[name] = ds
        if variable.get("drop", False):
            drop_from_output.append(name)

    # Alignment of all product variables:
    # The `observation` dimension is not guaranteed to be identical across all variables of the product.
    # For example: the cloud product does not define `cloud_top_pressure` for clear-sky scenes.
    # We therefore align all variables of the product along a joint `observation` dimension.
    print(f"{cl_prefix} Aligning variables")
    datasets = [band.set_index(observation=["station_index", "scene_id"]) for band in product_data.values()]
    ds = xr.merge(datasets, join="outer", compat="no_conflicts")

    # Compute the scene midpoint before assigning observations to hourly windows.
    start = ds.scene_start.astype("datetime64[ns]")
    end = ds.scene_end.astype("datetime64[ns]")
    ds = ds.assign_coords(scene_midtime=start + (end - start) / 2)
    record_coverage("alignment", ds)

    # Determine "valid" mask based on QA filters
    print(f"{cl_prefix} Applying quality filters")
    qa_filter_rules = cfg["satellite_filters"].get(product, {})
    valid_mask = quality_mask(ds, qa_filter_rules)

    # Apply the valid mask
    ds = ds.where(valid_mask, drop=True)
    record_coverage("quality_filtering", ds)

    # Fill undefined clear-sky properties only in the TROPOMI cloud product.
    if instrument == "tropomi" and product == "cloud":
        print(f"{cl_prefix} Resolving undefined cloud properties")
        ds = fill_undefined_cloud_data(ds)
        record_coverage("cloud_filling", ds)
    elif coverage is not None:
        coverage["cloud_filling"][product] = coverage["quality_filtering"][product]

    # Drop observations where any product variable is missing.
    print(f"{cl_prefix} Removing incomplete station–scene observations")
    ds = ds.dropna(dim="observation", how="any")
    record_coverage("removing_incomplete_observations", ds)

    # Transform the dataset to a (station, time) grid.
    print(f"{cl_prefix} Transforming to station-time grid")
    ds = to_station_time_grid(ds)
    record_coverage("converion_to_station_time_grid", ds)

    # Imputations
    ds_no_imp = ds  # re-use the original ds for monthly imputation, so the monthly means are not biased by the preceding daily imputation

    # Daily imputation
    print(f"{cl_prefix} Daily imputation")
    ds = daily_imputation(ds_no_imp)
    record_coverage("daily_imputation", ds)

    # Monthly imputation
    print(f"{cl_prefix} Monthly imputation")
    ds = monthly_imputation(ds, ds_no_imp)
    record_coverage("monthly_imputation", ds)

    # Drop the variables marked for omission
    if drop_from_output:
        print(f"{cl_prefix} Dropping variables: {drop_from_output}")
        ds = ds.drop_vars(drop_from_output)

    return ds


def process_satellite_gee_inference(cfg, data_dir):
    """
    Process satellite observations for inference and save one NetCDF file per instrument.

    During downloading, each satellite pixel centre is treated as a monitoring station.
    This allows us to reuse the same processing, quality filtering and imputation functions
    as during training data generation.

    The original satellite grids are saved separately by download_satellite_gee.py.
    We use them here to reshape the processed data from the (station, time) dimensions
    back to their original spatial grids:

    - TROPOMI: (time, latitude, longitude) on a regular 0.01 degree grid
    - MODIS: (time, y, x) on its native sinusoidal grid

    Both grids are preserved to avoid additional spatial resampling. During subsequent
    tabular data assembly, each street-scale pixel can therefore be associated with its
    corresponding satellite pixel in the same way as monitoring stations during training.

    Complete calendar months are processed to allow for daily and monthly imputation.
    Only the requested timestamps are retained in the final output.
    """

    satellite_dir = data_dir / "satellite_gee"

    # Determine requested time range
    hours = requested_hours(cfg)
    periods = hours.to_period("M")

    # iterate over instruments and their products
    for instrument, products in cfg["satellite_gee"].items():
        grid = xr.load_dataset(satellite_dir / f"{instrument}_grid.nc")
        output_fn = satellite_dir / f"satellite_{instrument}.nc"
        temporary_fn = output_fn.with_suffix(".nc.part")

        # iterate over individual products
        for i, product in enumerate(products):
            # keep all observations until daily and monthly imputation are complete
            parts = []
            for month in periods.unique():
                prefix = f"[{instrument}/{product}] [{month}]"
                ds = process_product(cfg, satellite_dir, instrument, product,
                                     month.start_time.date(), month.end_time.date(), prefix)
                parts.append(ds.sel(time=hours[periods == month]))

            # restore the row and column order used when sampling pixel centres
            ds = xr.concat(parts, dim="time")
            dims = ("time", "y", "x") if "x" in grid.dims else ("time", "latitude", "longitude")
            shape = (len(hours), grid.sizes[dims[1]], grid.sizes[dims[2]])
            output = grid.assign_coords(time=hours)
            for name, field in ds.data_vars.items():
                values = field.transpose("time", "station").data.reshape(shape)
                output[name] = (dims, values, field.attrs)

            # use the same product prefixes, flags and units as in the station file
            output.attrs.update(date_start=cfg["date_start"].isoformat(), date_end=cfg["date_end"].isoformat())
            save_product(output, product, temporary_fn, mode="w" if i == 0 else "a")

        temporary_fn.replace(output_fn)
        print(f"Final dataset saved to {output_fn}")


def main():
    """
    Process all satellite products, map them to the station-time grid, and save as one combined NetCDF4-file.
    Satellite variables marked with drop = true in `config.toml` are available during processing (e.g. for quality filtering)
    but omitted from the final output.

    Note, that GEE L3 data already includes certain quality filters applied before the L2 → L3 conversion
    (see `gee_filters_info.md`)

    The workflow of this script comprises:
    - Loading product with its variables separately
    - Applying scaling factors and resolving zenith angle cosines for MODIS data
    - Aligning all variables within a product on the observation-station grid
    - Computing each scenes mid-time based on its start-time and end-time
    - Applying quality filters defined in `config.toml`
    - Filling in undefined cloud properties for the TROPOMI cloud product
    - Removing incomplete observations, where at least one variable within each product is NaN
    - Transforming from the observation-station grid to the station-time grid
    - Daily imputation (filling missing hours with the temporally nearest valid observation at the same station on the same day)
    - Monthly imputation (filling remaining missing days with the mean of all valid observations at the same station within the same calendar month)
    - Dropping all variables marked with drop = true in `config.toml`
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    args = parser.parse_args()
    cfg = read_config(args.config)

    # use the same directory and station order as the downloader
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    satellite_dir = data_dir / "satellite_gee"
    out_fn = satellite_dir / "satellite_gee.nc"
    partial_out_fn = out_fn.with_suffix(".nc.part")

    shared_coords = None  # shared coordinates of the output array, intialized as None
    coverage = defaultdict(dict)  # keep track of coverage after each processing step

    # Iterate over the individual products and process them separately
    product_list = cfg["satellite_gee"].items()
    nr_products = sum(len(products) for products in cfg["satellite_gee"].values())
    e = 0
    for instrument, products in product_list:
        for product in products:

            # for status messages in the command line:
            e += 1
            product_str = f"{instrument}/{product}"
            cl_prefix = f"[{e}/{nr_products}] [{product_str}]"

            ds = process_product(cfg, satellite_dir, instrument, product, cfg["date_start"], cfg["date_end"], cl_prefix, coverage)

            # Writing to the combined output file.
            # For the first product, shared_coords is None, which creates a new outputfile (mode=w")
            print(f"{cl_prefix} Appending to {partial_out_fn}")
            if shared_coords is None:
                shared_coords = ds.coords.to_dataset()
                save_product(ds, product, partial_out_fn, mode="w")
            else:
                if not ds.coords.to_dataset().equals(shared_coords):
                    raise ValueError(f"Station or time coordinates differ for {product}")
                save_product(ds, product, partial_out_fn, mode="a")

    # Publish only after all products have been written successfully.
    partial_out_fn.replace(out_fn)
    print(f"Final dataset saved to {out_fn}")

    # Compare all products once their daily summaries are available.
    print("Plotting coverage overview")
    plot_coverage(satellite_dir, coverage)

if __name__ == "__main__":
    main()
