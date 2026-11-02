#!/usr/bin/env python3

import argparse
import json
import tomllib
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic

import netCDF4
import numpy as np

from shared import estimate_eta

SCRIPT_DIR = Path(__file__).parent
CHUNK_HOURS = 8760  # Hours per chunk; use None for the full time series.


def main():
    """
    Merge all station-level EEA input_filepaths into a single NetCDF4 dataset.

    The station-level input_filepaths are expanded to the full time domain (specified in the config) and pollutant space; Gaps are filled with NaN.
    Uses netCDF4 instead of xarray to write to the output file on station at a time.

    The output file is chunked with 1 station and `CHUNK_HOURS` hours per chunk.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml",
                        help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()
    with args.config.open("rb") as f:
        cfg = tomllib.load(f)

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

    # extracte time_start and time_end
    time_start = datetime.fromisoformat(str(cfg["time_start"])).replace(hour=0, minute=0, second=0, microsecond=0)
    time_end = datetime.fromisoformat(str(cfg["time_end"])).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    hours = int((time_end - time_start).total_seconds() / 3600)
    units = f"hours since {time_start:%Y-%m-%d %H:%M:%S}"

    # beginning of merge routine;
    # also track station identifiers and the metadata/pollutant variables encountered
    stations, coordinates, pollutants = set(), set(), set()
    started = monotonic()
    print(f"Merging {len(input_filepaths)} station input_filepaths into {out_fn}")
    print(f"UTC grid: {time_start} to {time_end} (exclusive), {hours} hourly timestamps")

    with netCDF4.Dataset(temporary_out_fn, "w") as output_ds:

        # set the dataset's dimensions
        output_ds.createDimension("station", len(input_filepaths))
        output_ds.createDimension("time", hours)
        output_ds.createVariable("station", str, ("station",))

        # set the `time` coordinates
        time = output_ds.createVariable("time", "i8", ("time",))
        time.setncatts({"units": units, "calendar": "proleptic_gregorian", "timezone": "UTC"})
        time[:] = np.arange(hours)

        # read and write one station at a time
        for i, input_fn in enumerate(input_filepaths):
            print(f"ETA {estimate_eta(started, i, len(input_filepaths))} | [{i + 1}/{len(input_filepaths)}] {input_fn.name}")

            with netCDF4.Dataset(input_fn) as input_ds:

                # determine station name
                station = str(input_ds["station"][0])

                # ensure that there are no station duplicates
                if station in stations:
                    raise ValueError(f"Duplicate station: {station}")
                stations.add(station)
                output_ds["station"][i] = station

                # decode each file's time units and map observations to integer hours;
                time = input_ds["time"]
                dates = netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "standard"))

                # `offset_hours` are hours since time_start
                offset_hours = np.asarray(netCDF4.date2num(dates, units, "proleptic_gregorian"))
                if not np.isfinite(offset_hours).all():
                    raise ValueError(f"Invalid timestamps in {input_fn}")

                # `time_indices` are the integer indices on the output time axis
                time_indices = np.rint(offset_hours).astype("int64")
                if len(np.unique(time_indices)) != len(time_indices):
                    raise ValueError(f"Duplicate timestamps in {input_fn}")

                # iterate over all pollutant variables in the input dataset
                for name, variable in input_ds.variables.items():
                    if name in ("station", "time"):
                        continue

                    # preserve descriptive metadata, but omit input_ds storage settings:
                    attrs = {key: variable.getncattr(key) for key in variable.ncattrs() if key not in ("_FillValue", "coordinates", "scale_factor", "add_offset", "_Unsigned")}

                    #  treatment of variables that do *not* depend on time (e.g. longitude, latitude)
                    if variable.dimensions == ("station",):
                        coordinates.add(name)
                        if name not in output_ds.variables:
                            numeric = np.dtype(variable.dtype).kind in "biuf"  # b = boolean, i = integer, u = unsigned integer, f = floating-point
                            output_ds.createVariable(name, "f8" if numeric else str, ("station",), **({"fill_value": np.nan} if numeric else {})).setncatts(attrs)
                        output_ds[name][i] = variable[0]

                    # Treatment of time-dependent variables (pollutant data)
                    elif set(variable.dimensions) == {"station", "time"}:
                        pollutants.add(name)
                        if name not in output_ds.variables:
                            # Compress in chunks of one station and the selected number of hours.
                            output_ds.createVariable(name, "f8", ("station", "time"), fill_value=np.nan, zlib=True, complevel=1, chunksizes=(1, hours if CHUNK_HOURS is None else min(CHUNK_HOURS, hours))).setncatts(attrs)

                        if len(time_indices):
                            values = np.ma.asarray(variable[:], dtype=float)
                            values = values[0, :] if variable.dimensions[0] == "station" else values[:, 0]  # agnostic about (station, time) or (time, station) ordering of dimensions
                            output_ds[name][i, time_indices] = values.filled(np.nan)
                    else:
                        raise ValueError(f"Unexpected dimensions for {name} in {input_fn}: {variable.dimensions}")

        # Finalize the dataset
        print("Finalizing output...", flush=True)
        for name in pollutants:
            output_ds[name].coordinates = " ".join(sorted(coordinates))

    # Change temporary file to final output file
    temporary_out_fn.replace(out_fn)

    elapsed = timedelta(seconds=int(monotonic() - started))
    print(f"Saved {out_fn}: {len(stations)} stations, {hours} timestamps, {len(pollutants)} pollutants. Elapsed: {elapsed}.", flush=True)

if __name__ == "__main__":
    main()
