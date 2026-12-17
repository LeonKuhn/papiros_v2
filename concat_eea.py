#!/usr/bin/env python3

import argparse
import json
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import netCDF4
import numpy as np

from shared import estimate_eta, read_config

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760  # Hours per chunk; use None for the full time series.


def read_station(input_fn, *, units):
    """
    Read station data from a single file and spreads it across the full time range, as defined in the used config file.
    Gaps are filled with NaN's.

    Returns the station name (string), temporal indices, and variables expanded corresponding to the temporal indices.
    """

    with netCDF4.Dataset(input_fn) as input_ds:

        # get station name
        station = str(input_ds["station"][0])

        # compute `time_indices`
        time = input_ds["time"]
        dates = netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "standard"))
        offset_hours = np.asarray(netCDF4.date2num(dates, units, "proleptic_gregorian"))
        if not np.isfinite(offset_hours).all():
            raise ValueError(f"Invalid timestamps in {input_fn}")
        time_indices = np.rint(offset_hours).astype("int64")
        if len(np.unique(time_indices)) != len(time_indices):
            raise ValueError(f"Duplicate timestamps in {input_fn}")

        # iterate over all variables contained in the dataset
        variables = []
        for name, variable in input_ds.variables.items():

            # skip dimension variables
            if name in ("station", "time"):
                continue

            # keep track of `attrs` dict
            attrs = {key: variable.getncattr(key) for key in variable.ncattrs()
                     if key not in ("_FillValue", "coordinates", "scale_factor", "add_offset", "_Unsigned")}

            # variables that only depend on station (mark as `coordinate`)
            if variable.dimensions == ("station",):
                numeric = np.dtype(variable.dtype).kind in "biuf"
                variables.append((name, "coordinate", numeric, attrs, variable[0]))

            # variables that depend on station and time
            elif set(variable.dimensions) == {"station", "time"}:
                values = np.ma.asarray(variable[:], dtype=np.float32)
                values = values[0, :] if variable.dimensions[0] == "station" else values[:, 0]
                variables.append((name, "pollutant", True, attrs, values.filled(np.nan)))
            else:
                raise ValueError(f"Unexpected dimensions for {name} in {input_fn}: {variable.dimensions}")

    return station, time_indices, variables


def main():
    """
    Merge all station-level EEA input_filepaths into a single NetCDF4 dataset.

    The station-level input_filepaths are expanded to the full time domain (specified in the config) and pollutant space; Gaps are filled with NaN.
    Worker processes read stations, while the main process writes the output file.

    The output file is chunked with 1 station and `CHUNK_HOURS` hours per chunk.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml",
                        help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--workers", "-w", type=int, default=1,
                        help="Number of station reader processes; 1 runs without a pool (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    cfg = read_config(args.config)

    # determine input / output directories
    eea_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data") / "eea"
    out_fn = eea_dir / "eea.nc"
    out_fn.parent.mkdir(parents=True, exist_ok=True)

    # The script will write to a temporary output file and then replace the final output only after a successful merge.
    temporary_out_fn = out_fn.with_suffix(out_fn.suffix + ".part")

    # determine available station-level filepaths in index order
    with (eea_dir / "index.json").open(encoding="utf-8") as source:
        index = json.load(source)["stations"]
    input_filepaths = [eea_dir / "station_level" / f"{station}.nc" for station in index]
    input_filepaths = [path for path in input_filepaths if path.is_file()]

    # extracte date_start and date_end
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]

    # include last day
    date_end = date_end + timedelta(days=1)
    hours = int((date_end - date_start).total_seconds() / 3600)
    units = f"hours since {date_start:%Y-%m-%d %H:%M:%S}"

    # beginning of merge routine
    # also track station identifiers and the metadata/pollutant variables encountered
    stations, coordinates, pollutants = set(), set(), set()
    started = monotonic()
    print(f"Merging {len(input_filepaths)} station input_filepaths into {out_fn}")
    print(f"UTC grid: {date_start} to {date_end - timedelta(days=1)} (inclusive), {hours} hourly timestamps")

    # Multiprocessing setup
    worker_fn = partial(read_station, units=units)
    use_mp = args.workers > 1
    if use_mp:
        worker_pool = get_context("spawn").Pool(args.workers)
    else:
        worker_pool = nullcontext()

    with worker_pool as pool, netCDF4.Dataset(temporary_out_fn, "w") as output_ds:

        # set the dataset's dimensions
        output_ds.createDimension("station", len(input_filepaths))
        output_ds.createDimension("time", hours)
        output_ds.createVariable("station", str, ("station",))

        # set the `time` coordinates
        time = output_ds.createVariable("time", "i8", ("time",))
        time.setncatts({"units": units, "calendar": "proleptic_gregorian", "timezone": "UTC"})
        time[:] = np.arange(hours)

        # Read stations in parallel and write results in index order.
        if use_mp:
            results = pool.imap(worker_fn, input_filepaths)
        else:
            results = map(worker_fn, input_filepaths)

        for i, result in enumerate(results):
            input_fn = input_filepaths[i]
            print(f"ETA {estimate_eta(started, i, len(input_filepaths))} | [{i + 1}/{len(input_filepaths)}] {input_fn.name}")

            # `result` contains the station, time indices, and the different variables
            station, time_indices, variables = result

            # catch duplicate stations
            if station in stations:
                raise ValueError(f"Duplicate station: {station}")
            stations.add(station)
            output_ds["station"][i] = station

            # iterate over variables and write their values to `output_ds`
            for name, kind, numeric, attrs, values in variables:

                # variables that only depend on station
                if kind == "coordinate":
                    coordinates.add(name)
                    if name not in output_ds.variables:
                        output_ds.createVariable(
                            name, "f8" if numeric else str, ("station",),
                            **({"fill_value": np.nan} if numeric else {}),
                        ).setncatts(attrs)
                    output_ds[name][i] = values

                # variables that depend on station and time
                else:
                    pollutants.add(name)
                    if name not in output_ds.variables:
                        output_ds.createVariable(
                            name, "f4", ("station", "time"), fill_value=np.nan,
                            zlib=True, complevel=1,
                            chunksizes=(1, hours if CHUNK_HOURS is None else min(CHUNK_HOURS, hours)),
                        ).setncatts(attrs)
                    if len(time_indices):
                        # Write the variable's data.
                        # catch invalid time indices
                        if np.any(time_indices >= hours) or np.any(time_indices < -hours):
                            raise IndexError(f"Time index outside output grid in {input_fn}")

                        # if all time indices are valid, proceed to writing the data
                        row = np.full(hours, np.nan, dtype=np.float32)
                        row[time_indices] = values
                        output_ds[name][i, :] = row

        # Finalize the dataset
        print("Finalizing output...")
        for name in pollutants:
            output_ds[name].coordinates = " ".join(sorted(coordinates))

    # Change temporary file to final output file
    temporary_out_fn.replace(out_fn)

    elapsed = timedelta(seconds=int(monotonic() - started))
    print(f"Saved {out_fn}: {len(stations)} stations, {hours} timestamps, {len(pollutants)} pollutants. Elapsed: {elapsed}.")

if __name__ == "__main__":
    main()
