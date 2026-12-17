#!/usr/bin/env python3

import argparse
import json
from contextlib import nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import pandas as pd
import pyarrow.parquet as pq

from shared import estimate_eta, read_config

SCRIPT_DIR = Path(__file__).parent
SOURCE_UTC_OFFSET_HOURS = 1  # EEA hourly Parquet timestamps use fixed UTC+1.
POLLUTANT_NAMES = {1: "SO2", 5: "PM10", 7: "O3", 8: "NO2", 10: "CO", 38: "NO", 6001: "PM2.5"}
UNIT_FACTORS = {"ug.m-3": 1.0, "mg.m-3": 1000.0, "ng.m-3": 0.001, "g.m-3": 1e6}
DATA_COLUMNS = ["Pollutant", "Value", "time"]  # columns to keep from the reported datafiles

def harmonize_units(df):
    """
    Convert the field `Value` to ug.m-3 in-place; reject unknown units and return x.
    """
    conversion_factors = df["Unit"].map(UNIT_FACTORS)

    if conversion_factors.isna().any():  # df[Unit] not defined in `UNIT_FACTORS`
        unknown = df.loc[conversion_factors.isna(), "Unit"].unique().tolist()
        raise ValueError(f"Unknown units: {unknown}")
    df["Value"] = pd.to_numeric(df["Value"], errors="raise").astype(float) * conversion_factors
    df["Unit"] = "ug.m-3"
    return df

def process_station(item, *, date_start, date_end, allowed_validity, allowed_verification, output_dir):
    """
    Process one station and save the results in a single file.

   `item` is a tuple of the form (station_id, station_dict), as obtained from iterating over index.items().

    All arguments after * are set in the call to `partial` in the multiprocessing setup below.
    This is required, as process_station must be defined outside of main(), but the required arguments are determined within main().

    Returns a tuple of the form (station_id, status_msg).
    """

    station_id, station_dict = item

    # extract station-level metadata
    station_metadata = {key: value for key, value in station_dict.items() if key not in ["sampling_points", "Air Quality Station EoI Code"]}

    # iterate over sampling points belonging to this station
    dataframes = []
    for sampling_point in station_dict["sampling_points"].values():
        fn = sampling_point["file"]  # filename

        # read dataset
        df = pq.read_table(fn).to_pandas().drop_duplicates()

        # Convert observation starts from fixed UTC+1 to UTC before time selection.
        start = pd.to_datetime(df["Start"], errors="raise")
        end = pd.to_datetime(df["End"], errors="raise")
        df["time"] = start - pd.Timedelta(hours=SOURCE_UTC_OFFSET_HOURS)

        # Apply data filters
        # For the definitions of `Validation` and `Verification` flags see:
        # https://dd.eionet.europa.eu/vocabulary/aq/observationvalidity/view
        # https://dd.eionet.europa.eu/vocabulary/aq/observationverification/view
        mask = (
            (end - start).eq(pd.Timedelta(hours=1)) &
            start.eq(start.dt.floor("h")) &
            df["AggType"].eq("hour") &
            df["Value"].notna() &
            df["Validity"].isin(allowed_validity) &
            df["Verification"].isin(allowed_verification) &
            (df["time"] >= date_start) &
            (df["time"] < date_end)
        )
        df = df.loc[mask]
        if df.empty:
            continue

        # harmonization
        df = harmonize_units(df)
        df["Pollutant"] = df["Pollutant"].map(POLLUTANT_NAMES)
        df = df[DATA_COLUMNS]

        dataframes.append(df)

    # merge the dataframes of this station
    if len(dataframes) == 0:
        status_msg = "No valid observations"
        return station_id, status_msg

    merged = pd.concat(dataframes, ignore_index=True)

    # average over duplicate [time, Pollutant] indices
    values = merged.groupby(["time", "Pollutant"])["Value"].mean()

    # build a Dataset with one concentration variable per pollutant
    ds = values.to_xarray().to_dataset(dim="Pollutant")
    ds = ds.expand_dims(station=[station_id])  # keep station metadata aligned when combining files
    ds = ds.assign_coords({name.lower().replace(" ", "_"): ("station", [value]) for name, value in station_metadata.items()})
    for variable in ds.data_vars.values():
        variable.attrs["units"] = "µg m-3"
    ds["time"].attrs["timezone"] = "UTC"
    ds["latitude"].attrs.update(standard_name="latitude", units="degrees_north")
    ds["longitude"].attrs.update(standard_name="longitude", units="degrees_east")

    # Store measurements as float32 and preserve station coordinates at double precision.
    out_fn = output_dir / f"{station_id}.nc"
    encoding = {name: {"dtype": "float32"} for name in ds.data_vars}
    encoding.update({name: {"dtype": "float64"} for name in ("latitude", "longitude")})
    ds.to_netcdf(out_fn, engine="netcdf4", encoding=encoding)

    status_msg = f"Written to {out_fn}"
    return station_id, status_msg

def main():
    """
    Iterate over all stations determined by `index_eea.py`. For each station,
    - load all corresponding sampling point data
    - apply quality filter criteria
    - harmonize the dataset
    - extract defined columns (`DATA_COLUMNS`)
    - average over duplicate ["time", "Pollutant"] indices (i.e. multiple simultaneous measurements of a pollutant at one station)
    - convert to an xarray.Dataset and store as NetCDF4 on disk.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--workers", "-w", type=int, default=1, help="Number of station worker_fn processes; 1 runs without a pool (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    cfg = read_config(args.config)

    # Include both configured boundary days
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]

    # convert to pandas timestamps, including last day
    date_start = pd.to_datetime(date_start, errors="raise")
    date_end = pd.to_datetime(date_end, errors="raise") + pd.Timedelta(days=1)

    # determine the shared directory for downloaded and station_level data
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    eea_dir = data_dir / "eea"
    print(f"Output files will be written to {eea_dir}")

    # quality assurance based on observations' `validity` and `verification`flags
    allowed_validity, allowed_verification = cfg["eea"]["validity"], cfg["eea"]["verification"]

    # load index
    index_fn = eea_dir / "index.json"
    with index_fn.open(encoding="utf-8") as source:
        index = json.load(source)["stations"]

    output_dir = eea_dir / "station_level"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Multiprocessing setup
    # Define the function used to process a single file
    worker_fn = partial(
        process_station,
        date_start=date_start, date_end=date_end,
        allowed_validity=allowed_validity, allowed_verification=allowed_verification,
        output_dir=output_dir,
    )

    time_started = monotonic()

    use_mp = args.workers > 1
    if use_mp:
        worker_pool = get_context("spawn").Pool(args.workers)
    else:
        worker_pool = nullcontext()

    with worker_pool as pool:
        if use_mp:
            results = pool.imap_unordered(worker_fn, index.items())
        else:
            results = map(worker_fn, index.items())

        # print names of saved files and stations with no matching observations
        for time_completed, (station_id, status_msg) in enumerate(results, start=1):
            print(f"ETA {estimate_eta(time_started, time_completed, len(index))} | "
                  f"[{time_completed}/{len(index)}] {station_id}: {status_msg}")

if __name__ == "__main__":
    main()
