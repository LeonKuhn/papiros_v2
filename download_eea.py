#!/usr/bin/env python3

import argparse
import csv
import io
import shutil
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import requests

BASE_URL = "https://eeadmz1-downloads-api-appservice.azurewebsites.net"
METADATA_URL = "https://discomap.eea.europa.eu/App/AQViewer/download?fqn=Airquality_Dissem.b2g.measurements"
SCRIPT_DIR = Path(__file__).parent
DATASET_ID = 2  # verified measurements (E1A dataset)


def download_metadata(session: requests.Session, destination):
    """
    Fetch the station's metadata and save it in `destination`.
    """

    destination.mkdir(parents=True, exist_ok=True)
    temp_path = destination / "metadata.csv.part"
    zip_path = destination / "metadata.zip.part"
    try:
        # request the complete table, using the same request as the viewer's Download button
        payload = {"Page": 0, "SortBy": None, "SortAscending": True, "RequestFilter": {}}
        with session.post(METADATA_URL, json=payload, stream=True, timeout=180) as response:
            response.raise_for_status()
            with zip_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)

        # extract the CSV without changing its original column names or contents
        with ZipFile(zip_path) as archive:
            with archive.open("DataExtract.csv") as source, temp_path.open("wb") as output:
                shutil.copyfileobj(source, output)

        # the online table export is comma-delimited
        with temp_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)

            # reject empty tables and records with an inconsistent number of fields
            row_count = 0
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed metadata row: {reader.line_num}")
                row_count += 1
            if not row_count:
                raise ValueError("Metadata contains no records")

        # mark the download complete only after validation
        temp_path.replace(destination / "metadata.csv")

    finally:
        # remove any partial file left after a failure or interruption
        temp_path.unlink(missing_ok=True)
        zip_path.unlink(missing_ok=True)

    print(f"Saved metadata to {destination / 'metadata.csv'}")


def get_urls(session, pollutant):
    """
    Fetch all verified measurement URLs for a given `pollutant`.
    """

    # request complete series for all stations; bbox/time filtering happens later
    payload = {"countries": [], "cities": [], "pollutants": [pollutant], "dataset": DATASET_ID}

    # send the request and raise an error if the API reports a failure
    response = session.post(f"{BASE_URL}/ParquetFile/urls", json=payload, timeout=180)
    response.raise_for_status()

    # read file URLs from the CSV response, ignoring the header and empty rows
    urls = [row[0].strip() for row in csv.reader(io.StringIO(response.text)) if row and row[0].strip().startswith(("https://", "http://"))]

    # remove duplicate URLs while preserving their order
    return list(dict.fromkeys(urls))


def download_file(session: requests.Session, url, destination):
    """
    For a given `url`, download the corresponding file and save it in `destination`.

    Stream to a temporary file and renames it on completion.
    Remove partial files on failure or interruption.
    """

    # extract the filename from the URL
    name = Path(unquote(urlsplit(url).path)).name

    # check for malformed names
    if name in {".", "..", ""}:
        raise ValueError(f"URL has no valid filename: {url}")

    # skip files that have already been downloaded
    final_path = destination / name
    if final_path.is_file() and final_path.stat().st_size > 0:
        print(f"Skipping existing {name}")
        return

    # use a temporary filename so interrupted downloads are not marked complete
    temp_path = final_path.with_name(name + ".part")
    try:
        # write the response in chunks instead of keeping the whole file in memory
        with session.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with temp_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)

        # reject empty downloads, then rename the completed file
        if temp_path.stat().st_size == 0:
            raise ValueError(f"Downloaded file is empty: {name}")
        temp_path.replace(final_path)

    finally:
        # remove any partial file left after a failure or interruption
        temp_path.unlink(missing_ok=True)


def main():
    """
    Download verified EEA measurements for the selected pollutants.

    Datafiles and URL lists are saved, separated by pollutant, under the output directory.
    Supports continuous downloading in case failure occurs for individual datafiles, or if the script is interrupted and restarted.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml",
                        help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()
    with args.config.open("rb") as f:
        cfg = tomllib.load(f)

    # determine the shared directory for downloaded and station_level data
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # keep track of download failures
    failures = 0

    # Create a single HTTP session for all requests
    with requests.Session() as session:

        # fetch the stations' metadata
        download_metadata(session, data_dir / "eea")

        # iterate over requested pollutants
        for pollutant in cfg["eea"]["pollutants"]:

            # request file URLs from API
            urls = get_urls(session, pollutant)

            # create a separate output sub-directory
            destination = data_dir / "eea" / pollutant
            destination.mkdir(parents=True, exist_ok=True)

            # save the URL list for reference
            with (destination / "urls.csv").open("w", newline="") as manifest:
                csv.writer(manifest).writerows([["url"], *[[url] for url in urls]])

            # download each file; completed files are skipped by download_file
            for i, url in enumerate(urls, start=1):
                print(f"[{i}/{len(urls)}] [{pollutant}] {url}")
                try:
                    download_file(session, url, destination)
                except (requests.RequestException, OSError, ValueError) as error:
                    failures += 1
                    print(f"Failed: {error}")

    # report the total number of failed downloads
    print(f"\nFinished with {failures} failure(s).")

if __name__ == "__main__":
    main()
