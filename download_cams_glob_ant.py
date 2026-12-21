#!/usr/bin/env python3

import argparse
import os
from pathlib import Path
from zipfile import ZipFile

import cdsapi

from shared import read_config, requested_hours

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

    cfg = read_config(args.config)

    # download the global inventories into the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    download_cams_glob_ant(cfg, data_dir)


def inventory_files(version_dir, variable, years):
    """
    For each requested year, return the expected path of the extracted NetCDF file
    and the path of a local ZIP archive containing it, if available.
    """

    # existing archives can contain several years of the same pollutant
    archives = {}
    paths = [version_dir / f"{variable}.zip", *version_dir.glob(f"{variable}-*.zip")]
    for path in paths:
        if path.is_file():
            with ZipFile(path) as archive:
                archives.update({name: path for name in archive.namelist()})

    # use the same filenames as the Atmosphere Data Store
    files = {}
    for year in years:
        filename = f"CAMS-GLOB-ANT_{version_dir.name}_{variable.replace('_', '-')}_{year}.nc"
        files[year] = (version_dir / variable / filename, archives.get(filename))

    return files


def ads_client():
    """
    Uses ADS credentials to authenticate and return a CDS API Client instance
    """

    # read ADS credentials from ADSAPI_RC or the default ~/.adsapirc
    adsapirc_path = Path(os.environ.get("ADSAPI_RC", "~/.adsapirc")).expanduser()
    if not adsapirc_path.is_file():
        raise SystemExit(
            f"ADS credentials file not found: {adsapirc_path}\n"
            "Create ~/.adsapirc with your ADS API credentials, or set ADSAPI_RC to an existing credentials file.\n"
            "See https://ads.atmosphere.copernicus.eu/how-to-api"
        )
    credentials = cdsapi.api.read_config(adsapirc_path)

    return cdsapi.Client(url=credentials["url"], key=credentials["key"])


def download_cams_glob_ant(cfg, data_dir):
    """
    Download missing years of the global inventories.
    Note: Because CAMS-GLOB-ANT downloads are always global, the downloaded data is shared between the
    training data generation and inference pipelines.
    """

    # Create output directory
    version_str = f"v{cfg['cams_glob_ant']['version']}"
    output_dir = data_dir / "cams_glob_ant" / version_str
    output_dir.mkdir(parents=True, exist_ok=True)

    # only request years that contain selected hours
    years = requested_hours(cfg).year.unique()
    variables = cfg["cams_glob_ant"]["variables"]

    # iterate over requested variables and download them
    # skip years that are already downloaded
    client = None  # instantiate `client` lazily (only if a download is actually required)

    for i, var in enumerate(variables, start=1):
        files = inventory_files(output_dir, var, years)
        missing = [str(year) for year, (path, archive) in files.items() if not path.is_file() and archive is None]
        if not missing:
            print(f"[{i}/{len(variables)}] Using local inventories for {var}")
            continue

        # only read ADS credentials when the first download is needed
        if client is None:
            client = ads_client()

        # keep the original archive when adding years to an existing download
        output_fn = output_dir / f"{var}.zip"
        if output_fn.exists():
            output_fn = output_dir / f"{var}-{'-'.join(missing)}.zip"

        request = {"source": ["anthropogenic"], "version": [version_str], "variable": [var], "year": missing}
        temporary_fn = output_fn.with_suffix(".zip.part")
        print(f"[{i}/{len(variables)}] Download to {output_fn}")

        # publish the completed file and remove partial downloads
        try:
            client.retrieve(DATASET, request, str(temporary_fn))
            temporary_fn.replace(output_fn)
        finally:
            temporary_fn.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
