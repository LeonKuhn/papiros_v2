#!/usr/bin/env python3

import argparse
import csv
import json
import re
from decimal import Decimal
from glob import glob
from pathlib import Path
from time import monotonic

import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import Point, Polygon

from shared import estimate_eta, read_config

SCRIPT_DIR = Path(__file__).parent
STATION_IDENTIFIER = "Air Quality Station EoI Code" # metadata column used to identify stations across pollutants and instruments
COORDINATE_TOLERANCE = 0.0001  # Maximum allowed coordinate range, in degrees.

# Metadata stored on the station level, and sampling point level
STATION_LEVEL_METADATA_COLUMNS = ["Latitude", "Longitude", "Air Quality Station Area", "Air Quality Station Type", STATION_IDENTIFIER]
SAMPLING_POINT_LEVEL_METADATA_COLUMNS = ["Measurement Method"]
METADATA_COLUMNS = STATION_LEVEL_METADATA_COLUMNS + SAMPLING_POINT_LEVEL_METADATA_COLUMNS


class AmbiguousStationError(ValueError):
    """
    Raised if station cannot be uniquely be identified based on the given metadata.
    Allows build_station_index to continue if this specific error occurs for individual files, while it breaks on others.
    """

def resolve_coordinates(coordinates):
    """
    Return the mean of distinct coordinates (set of latitudes or longitude) within tolerance.
    Raise ValueError for empty, nonfinite, or conflicting coordinates.
    """
    coordinates = pd.to_numeric(pd.Series(list(coordinates), dtype=object), errors="raise").drop_duplicates()
    bounds = [Decimal(str(value)) for value in coordinates]
    if not bounds or not all(value.is_finite() for value in bounds) or max(bounds) - min(bounds) > Decimal(str(COORDINATE_TOLERANCE)):
        raise ValueError(f"Invalid or conflicting coordinates: {coordinates.tolist()}")
    return float(coordinates.mean())


def get_samplingpoint_metadata(df, metadata_df):
    """
    Resolve the Samplingpoint in `df` using `metadata_df`.

    Return the station identifier and matching metadata rows.

    Raise ValueError for unrecognized identifier format.
    Raise AmbiguousStationError if the matching metadata does not identify one station clearly.
    """

    # read the Samplingpoint field stored in the df; this must be unique across the df.
    sp = df.Samplingpoint.drop_duplicates()
    if len(sp) != 1:
        raise ValueError(f"Expected exactly one `Samplingpoint` entry, found {len(sp)}")
    sp = sp.item()

    # Try to remove country prefix (e.g. DE/) and search for it in metadata_df["Sampling Point Id"] directly
    point = sp.split("/", 1)[-1]
    md = metadata_df[metadata_df["Sampling Point Id"].eq(point)]

    # if formats differ (md.empty), we follow a backup approach:
    # extract a search token using known provider formats
    if md.empty:
        sp_regexes = [
            r"(?:^|/)(HR_DOC_TYPE_D_SPO_\d+)$",         # Croatian stations
            r"(?:^|/)SP_(\d+)_",                        # Spanish stations
            r"(?:^|/)((?:GB|GIB)_SamplingPoint_\d+)$",  # UK/Gibraltar
            r"(?:^|/)SPO[-_.](?:[A-Z]{2}_)?([^_]+)"     # other supported formats
        ]

        # extract the first capture group from the first matching regex
        for pattern in sp_regexes:
            match = re.search(pattern, sp)
            if match:
                station = match.group(1)
                break
        else:
            raise ValueError(f"Unrecognized sampling-point format: {sp}; Check sp_regexes.")

        # retain rows whose Sampling Point Id contains the captured token literally
        md = metadata_df[metadata_df["Sampling Point Id"].str.contains(station, regex=False, na=False)]

    md = md[METADATA_COLUMNS].drop_duplicates()

    if md.empty:
        raise AmbiguousStationError(f"No metadata match for {sp}")

    # resolve coordinate conflicts on the sampling point level
    for column in ["Latitude", "Longitude"]:
        try:
            md[column] = resolve_coordinates(md[column])
        except ValueError as error:
            conflicts = {column: md[column].unique().tolist()}
            raise AmbiguousStationError(f"Invalid or conflicting metadata: {conflicts}") from error

    # other metadata must agree exactly; coordinates outside tolerance remain conflicting.
    md = md.drop_duplicates()
    if len(md) != 1:
        conflicts = {column: md[column].unique().tolist() for column in METADATA_COLUMNS if md[column].nunique(dropna=False) > 1}
        raise AmbiguousStationError(f"Invalid or conflicting metadata: {conflicts}")

    return md


def build_station_index(all_fn, metadata_df, metadata_conflict_report_path):
    """
    Each filename corresponds to one sampling point. Assign each sampling point to a station name based on information from `metadata_df`.
    Also track selected metadata (`METADATA_COLUMNS`)

    Metadata conflicts are logged in `metadata_conflict_report_path`.
    """

    # collect sampling points under their station identifier
    index = {}
    conflict_files = []
    all_fn = list(all_fn)

    # start a new metadata conflict report for this run
    with metadata_conflict_report_path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(["filename", "level", "identifier", "error"])

        # iterate over files
        started = monotonic()
        for i, fn in enumerate(all_fn, start=1):
            print(f"ETA {estimate_eta(started, i - 1, len(all_fn))} | [{i}/{len(all_fn)}] {fn}")

            # read Samplingpoint from datafiles, fetch corresponding metadata
            df = pq.read_table(fn, columns=["Samplingpoint"]).to_pandas().drop_duplicates()
            try:
                md = get_samplingpoint_metadata(df, metadata_df)

            except AmbiguousStationError as error:
                # write to conflict report
                conflict_files.append(fn)
                writer.writerow([fn, "sampling point", df.Samplingpoint.item(), str(error)])
                report.flush()
                continue

            # use the sampling point identifier from the record as its key
            entry = md.iloc[0].to_dict()
            station_identifier = entry[STATION_IDENTIFIER]
            sampling_point = df.Samplingpoint.item()
            sampling_points = index.setdefault(station_identifier, {})
            if sampling_point in sampling_points:
                raise ValueError(f"Multiple files for sampling point {sampling_point}: {sampling_points[sampling_point]['file']}, {fn}")
            sampling_points[sampling_point] = {"file": str(fn), **entry}

    return index


def aggregate_station_level_metadata(index, metadata_conflict_report_path):
    """
    Moves selected metadata from the sampling point level to the station level in the index.

    Latitude and Longitude are resolved using `resolve_coordinates`, if they agree within `COORDINATE_TOLERANCE`.
    Other station-level metadata must be identical across all sampling points of each station.
    """

    # build a new index, leaving the original record-level metadata unchanged
    new_index = {}

    # if station-level metadata conflicts arise, write them to the metadata conflict report
    with metadata_conflict_report_path.open("a", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)

        for station_id, sampling_points in index.items():
            station_metadata = {}

            try:
                for column in STATION_LEVEL_METADATA_COLUMNS:
                    values = pd.Series([record[column] for record in sampling_points.values()]).drop_duplicates() # collect the distinct values reported by this station's sampling points
                    if column in ["Latitude", "Longitude"]:
                        station_metadata[column] = resolve_coordinates(values)
                    elif len(values) == 1:
                        station_metadata[column] = values.iloc[0]
                    else:
                        raise ValueError("Conflicting metadata")

            except ValueError:
                # exclude the whole station and report each affected file
                conflicts = {column: values.tolist()}
                for record in sampling_points.values():
                    writer.writerow([record["file"], "station", station_id, f"Invalid or conflicting metadata: {conflicts}"])
                continue

            # assemble new index
            new_index[station_id] = {
                **station_metadata,
                "sampling_points": {
                    sampling_point: {key.lower().replace(" ", "_"): value for key, value in record.items() if key not in STATION_LEVEL_METADATA_COLUMNS}
                    for sampling_point, record in sampling_points.items()
                },
            }

    return new_index


def main():
    """
    Create and save a station-level index of the downloaded EEA data.

    This index groups all sampling points belonging to one station, and tracks selected metadata (`METADATA_COLUMNS`).
    The index and an metadata conflict report are saved under <data_dir>/eea.
    """

    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--ignore_polygon", action="store_true", help="Skip filtering stations by the configured spatial polygon (helpful to obtain an index of all stations)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # read spatial polygon
    vertices = None if args.ignore_polygon else cfg.get("spatial_polygon")
    polygon = Polygon(vertices) if vertices is not None else None

    # determine the shared directory for downloaded and station_level data
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    eea_dir = data_dir / "eea"

    # find downloaded Parquet files for the configured pollutants
    all_fn = [fn for pollutant in cfg["eea"]["pollutants"] for fn in glob(str(eea_dir / pollutant / "*.parquet"))]
    if not all_fn:
        raise ValueError(f"No Parquet files found for the configured pollutants in {eea_dir}")

    # load metadata
    metadata_path = eea_dir / "metadata.csv"
    metadata_df = pd.read_csv(metadata_path, sep=",", dtype=str, keep_default_na=False)

    # build the index
    metadata_conflict_report_path = metadata_path.with_name("metadata_conflicts.csv")
    index = build_station_index(all_fn, metadata_df, metadata_conflict_report_path)

    # once every file has been assigned, resolve and promote station-level fields.
    index = aggregate_station_level_metadata(index, metadata_conflict_report_path)

    # filter resolved station coordinates, preserving their index order.
    if polygon is not None:
        station_count = len(index)
        index = {station: metadata for station, metadata in index.items() if polygon.covers(Point(metadata["Longitude"], metadata["Latitude"]))}
        print(f"\nFiltering by spatial polygon retained {len(index)} of {station_count} stations.")

    # save the index
    index_path = metadata_path.with_name("index.json")
    data = {"identifier_column": STATION_IDENTIFIER, "stations": index}
    with index_path.open("w", encoding="utf-8") as output:
        json.dump(data, output, indent=2, ensure_ascii=False)
        output.write("\n")

    # report the saved index location and number of indexed stations
    print(f"\nSaved {len(index)} stations to {index_path}")

    # todo it mike make sense to save a version of the index UNFILTERED, so the choice of the spatial polygon is easier to justify.

    # count warnings from the report; a station conflict has one row per affected file
    warning_counts = {"station": 0, "sampling point": 0}
    conflicting_stations = set()
    with metadata_conflict_report_path.open(encoding="utf-8", newline="") as report:
        for row in csv.DictReader(report):
            warning_counts[row["level"]] += 1
            if row["level"] == "station":
                conflicting_stations.add(row["identifier"])

    print(f"\nSampling-point-level conflict warnings: {warning_counts['sampling point']}.")
    print(f"Station-level conflict warnings: {warning_counts['station']} ({len(conflicting_stations)} stations).")
    print(f"See {metadata_conflict_report_path}.")

if __name__ == "__main__":
    main()
