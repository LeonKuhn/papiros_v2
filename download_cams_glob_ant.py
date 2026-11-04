#!/usr/bin/env python3

import argparse
import os
import tomllib
from datetime import date
from pathlib import Path

import cdsapi
import yaml

SCRIPT_DIR = Path(__file__).parent
DATASET = "cams-global-emission-inventories"


def main():
    """
    Download global CAMS-GLOB-ANT emissions from the Atmosphere Data Store.
    See https://ads.atmosphere.copernicus.eu/datasets/cams-global-emission-inventories?tab=download
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    args = parser.parse_args()
    with args.config.open("rb") as source:
        cfg = tomllib.load(source)

    # read the ADS API key from ADSAPI_RC or the default ~/.adsapirc
    adsapirc_path = Path(os.environ.get("ADSAPI_RC", "~/.adsapirc")).expanduser()
    if not adsapirc_path.is_file():
        raise SystemExit(
            f"ADS credentials file not found: {adsapirc_path}\n"
            "Create ~/.adsapirc with your ADS API credentials, or set ADSAPI_RC to an existing credentials file.\n"
            "See https://ads.atmosphere.copernicus.eu/how-to-api"
        )
    with adsapirc_path.open() as credentials_file:
        credentials = yaml.safe_load(credentials_file)

    # define the requested hourly time range, including both boundary days
    start_date = date.fromisoformat(cfg["time_start"])
    start_end = date.fromisoformat(cfg["time_end"])
    years = [str(year) for year in range(start_date.year, start_end.year + 1)]

    variables = cfg["cams_glob_ant"]["variables"]
    version = cfg["cams_glob_ant"]["version"]

    # create output directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    version_str = f"v{version}"
    output_dir = data_dir / "cams-glob-ant" / version_str
    output_dir.mkdir(parents=True, exist_ok=True)

    # request emission data, one pollutant at a time
    client = cdsapi.Client(url=credentials["url"], key=credentials["key"])
    for i, var in enumerate(variables, start=1):
        output_fn = output_dir / f"{var}.zip"

        # if a corresponding file exists, continue
        if output_fn.is_file():
            print(f"[{i}/{len(variables)}] Already exists at {output_fn}")
            continue

        request = {"source": ["anthropogenic"], "version": [version_str], "variable": [var], "year": years}
        temporary_fn = output_fn.with_suffix(".zip.part")
        print(f"[{i}/{len(variables)}] Download to {output_fn}")

        # tename the completed file; remove partial file on failure
        try:
            client.retrieve(DATASET, request, str(temporary_fn))
            temporary_fn.replace(output_fn)
        finally:
            temporary_fn.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
