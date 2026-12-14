#!/usr/bin/env python3

import argparse
import os
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import xarray as xr
from oauthlib.oauth2 import BackendApplicationClient
from rasterio.io import MemoryFile
from requests_oauthlib import OAuth2Session

from shared import estimate_eta, read_station_locations, read_config, streetscale_raster, polygon_to_bbox, subselect_raster_at_center

SCRIPT_DIR = Path(__file__).parent
URL = "https://sh.dataspace.copernicus.eu/process/v1"
DEM_RESOLUTION = 1 / 3600  # Resolution at which the data is downloaded

def get_oauth():
    """
    Loads CDSE credentials and returns an oauth object, which must be passed on to the `download_dem` function below.
    """

    # Load credentials from CDSEAPI_RC or the default ~/.cdserc.
    cdserc_path = Path(os.environ.get("CDSEAPI_RC", "~/.cdserc")).expanduser()
    if not cdserc_path.is_file():
        raise SystemExit(
            f"CDSE credentials file not found: {cdserc_path}\n"
            "Create ~/.cdserc with your OAuth client credentials, or set CDSEAPI_RC to an existing credentials file.\n"
            "See https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings"
        )
    with cdserc_path.open("rb") as credentials:
        config = tomllib.load(credentials)

    # Exchange the client credentials for an access token.
    client = BackendApplicationClient(client_id=config["client_id"])
    oauth = OAuth2Session(client=client)

    oauth.fetch_token(
        token_url="https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
        client_secret=config["client_secret"],
        include_client_id=True
    )

    return oauth

def download_dem(bbox, *, oauth):
    """
    Download DEM data for a given `bbox` from CDSE and return as xarray Dataset.
    `oauth` is the OAuth client as returned by `get_oauth` above.
    """

    # Request data
    evalscript = """
    //VERSION=3
    function setup() {
        return {
            input: ["DEM"],
            output: { bands: 1, sampleType: "FLOAT32" }
        };
    }

    function evaluatePixel(sample) {
        return [sample.DEM];
    }
    """

    request = {
        "input": {
            "bounds": {
                "bbox": list(bbox),
                "properties": {
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
                }
            },
            "data": [{
                "type": "dem",
                "dataFilter": {"demInstance": "COPERNICUS_30"},
                "processing": {
                    "upsampling": "BILINEAR",
                    "downsampling": "BILINEAR"
                }
            }]
        },
        "output": {
            "resx": DEM_RESOLUTION,
            "resy": DEM_RESOLUTION,
            "responses": [{
                "identifier": "default",
                "format": {"type": "image/tiff"}
            }]
        },
        "evalscript": evalscript
    }

    # Download the GeoTIFF into memory
    response = oauth.post(URL, json=request, timeout=120)
    response.raise_for_status()

    # Convert the raster to a georeferenced xarray dataset
    with MemoryFile(response.content) as memfile:
        with memfile.open() as src:
            elevation = src.read(1, masked=True).filled(np.nan).astype(np.float32)
            transform = src.transform

            latitude = transform.f + (np.arange(src.height) + 0.5) * transform.e
            longitude = transform.c + (np.arange(src.width) + 0.5) * transform.a

    ds = xr.Dataset(
        data_vars={
            "elevation": (
                ("latitude", "longitude"),
                elevation,
                {
                    "units": "m",
                    "long_name": "Surface elevation",
                    "standard_name": "height_above_reference_ellipsoid"
                }
            )
        },
        coords={
            "latitude": ("latitude", latitude, {"units": "degrees_north"}),
            "longitude": ("longitude", longitude, {"units": "degrees_east"})
        },
        attrs={
            "source": "Copernicus DEM GLO-30",
            "crs": "EPSG:4326"
        }
    )

    return ds

def main():
    """
    Downloads Copernicus DEM data from the Copernicus Data Space Ecosystem (CDSE).
    Requires creation of an "OAuth client" in the User's dashboard, accessible under
        https://shapps.dataspace.copernicus.eu/dashboard/#/account/settings
    Credentials are read from CDSEAPI_RC or the default ~/.cdserc, with structure
        client_id = "..."
        client_secret = "..."
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--force_redownload", action="store_true", help="Download every station again and replace existing files")
    args = parser.parse_args()

    cfg = read_config(args.config)

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # create a separate output sub-directory
    out_dir = data_dir / "copernicus_dem"
    out_dir.mkdir(parents=True, exist_ok=True)

    # raster configuration
    raster_bbox = polygon_to_bbox(cfg["spatial_polygon"])
    raster = streetscale_raster(raster_bbox, cfg["raster"]["resolution"])
    raster_extent = cfg["raster"]["extent"]

    # use station coordinates from the merged EEA dataset
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")

    # skip completed station files unless a fresh download was requested
    pending = []
    for station, lat, lon in zip(stations, latitudes.values, longitudes.values):
        output_fn = out_dir / f"{station}.nc"
        if args.force_redownload or not output_fn.is_file():
            pending.append((output_fn, lat, lon))
    print(f"Skipping {len(stations) - len(pending):,} existing DEM files. {len(pending):,} stations to download.")
    if not pending:
        return

    # authenticate and estimate progress from the remaining downloads
    oauth = get_oauth()
    started = monotonic()
    total = len(pending)
    for i, (output_fn, lat, lon) in enumerate(pending, start=1):
        print(f"ETA {estimate_eta(started, i - 1, total)} | [{i}/{total}] {output_fn}")

        # slice the shared grid to the coordinate points inside the station bbox.
        station_lon, station_lat = subselect_raster_at_center(raster, lon, lat, raster_extent)
        target_lon, target_lat = station_lon[0, :], station_lat[:, 0]

        # add one extra pixel on each side of the bbox to ensure interpolation also works at the bbox's edges.
        station_bbox = (
            target_lon[0] - DEM_RESOLUTION,
            target_lat[0] - DEM_RESOLUTION,
            target_lon[-1] + DEM_RESOLUTION,
            target_lat[-1] + DEM_RESOLUTION,
        )

        # download data
        ds = download_dem(station_bbox, oauth=oauth)

        # interpolate to the station grid
        station_dem = ds.interp(longitude=target_lon, latitude=target_lat, method="linear")

        # publish only after the station file has been written completely
        with TemporaryDirectory(dir=out_dir) as temp_dir:
            temporary = Path(temp_dir) / output_fn.name
            station_dem.to_netcdf(temporary)
            temporary.replace(output_fn)


if __name__ == "__main__":
    main()
