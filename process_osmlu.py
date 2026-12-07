#!/usr/bin/env python3

import argparse
import re
from contextlib import nullcontext
from functools import partial
from math import ceil, floor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from shared import estimate_eta, polygon_to_bbox, read_config, read_station_locations, streetscale_raster, subselect_raster_at_center

SCRIPT_DIR = Path(__file__).resolve().parent
WGS84 = "EPSG:4326" # to inform Rasterio, that bbox coodinates are lat/lon in degrees
NODATA = 0


def read_class_legend(path):
    """
    Convert the QGIS color table to NetCDF flag attributes.
    This is required so that numerically encoded landuse classes can be identified by their name.
    """

    # Read each code and label, skipping the color channels and NoData.
    values, meanings = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        code, _, _, _, _, label = line.split(maxsplit=5)
        if int(code) != NODATA:
            values.append(int(code))
            meanings.append(re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"))

    return {"flag_values": np.array(values, dtype=np.uint8), "flag_meanings": " ".join(meanings)}


def get_sourcefile_metadata(source_paths):
    """
    Read and store the metadata of each input file.
    """

    sources = []
    for path in source_paths:
        # List GeoTIFFs in the folder or archive in filename order.
        filenames = [str(file) for file in sorted(path.iterdir()) if file.suffix.lower() in {".tif", ".tiff"}]

        # Extract each raster's native CRS, bounds, and transform.
        for filename in filenames:
            with rasterio.open(filename) as src:
                sources.append((filename, src.crs, src.bounds, src.transform))

    return sources


def read_osmlu(bbox, source_file_data):
    """
    Yield native-resolution country windows for a WGS84 bbox.
    """

    for filename, crs, bounds, transform in source_file_data:

        # convert bbox to the projection of the OSMlanduse file, then check for overlap
        left, bottom, right, top = transform_bounds(WGS84, crs, *bbox)
        overlap = (max(left, bounds.left), max(bottom, bounds.bottom), min(right, bounds.right), min(top, bounds.top))
        if overlap[0] >= overlap[2] or overlap[1] >= overlap[3]:
            continue

        # Compute window to extract from the source file
        window = from_bounds(*overlap, transform=transform)
        with rasterio.open(filename) as src:
            col_start = max(0, floor(window.col_off) - 1)
            row_start = max(0, floor(window.row_off) - 1)
            col_stop = min(src.width, ceil(window.col_off + window.width) + 1)
            row_stop = min(src.height, ceil(window.row_off + window.height) + 1)
            crop = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)

            # Read from the source file within the required window and fill missing data
            pixels = src.read(1, window=crop, masked=True).filled(NODATA)
            crop_transform = src.window_transform(crop)

        yield pixels, crop_transform, crs


def resample_osmlu(crops, target_lon, target_lat):
    """
    Resample class codes to the target grid and keep the first valid class at each pixel.
    """

    # Derive pixel spacing and the northwestern corner from the target centers.
    pixel_width = target_lon[1] - target_lon[0]
    pixel_height = target_lat[1] - target_lat[0]
    west = target_lon[0] - pixel_width / 2
    north = target_lat[-1] + pixel_height / 2
    transform = from_origin(west, north, pixel_width, pixel_height)

    # Start with an empty (NODATA) array
    # This will be iteratively filled and finally turned into an xarray Dataset
    land_use = np.full((target_lat.size, target_lon.size), NODATA, dtype=np.uint8)

    # Iterate over the overlapping source files
    for pixels, src_transform, src_crs in crops:
        # Start with an empty array
        projected = np.empty_like(land_use)

        # Reproject source data into the empty array (`projected`)
        reproject(pixels, projected, src_transform=src_transform, src_crs=src_crs, src_nodata=NODATA,
                  dst_transform=transform, dst_crs=WGS84, dst_nodata=NODATA, resampling=Resampling.nearest)

        # Copy to the final array (`land_use`), but only where entries are valid data
        np.copyto(land_use, projected, where=land_use == NODATA)

    # Return final dataset
    return xr.Dataset(
        data_vars={"land_use": (("latitude", "longitude"), land_use[::-1], {"long_name": "OSMLanduse class code"})},
        coords={
            "latitude": ("latitude", target_lat, {"units": "degrees_north"}),
            "longitude": ("longitude", target_lon, {"units": "degrees_east"}),
        },
        attrs={"source": "OSMLanduse", "crs": WGS84},
    )


def process_station(station_raster, *, source_file_data, class_legend, out_dir):
    """
    Process a single station; This function is broadcasted along multiple processors, if --workers > 1.
    """

    # Crop the intersecting country rasters to the station grid centers.
    station, (station_lon, station_lat) = station_raster
    target_lon, target_lat = station_lon[0, :], station_lat[:, 0]
    station_bbox = (target_lon[0], target_lat[0], target_lon[-1], target_lat[-1])
    crops = read_osmlu(station_bbox, source_file_data)

    # Resample the crops and write the station file with its class legend.
    dataset = resample_osmlu(crops, target_lon, target_lat)
    dataset["land_use"].attrs.update(class_legend)
    output_path = out_dir / f"{station}.nc"
    dataset.to_netcdf(output_path, encoding={"land_use": {"_FillValue": NODATA}})

    # Return output_path to print in stdout
    return output_path


def main():
    """
    Load pre-downloaded OSMlanduse data and regrid them to the street-scale raster.
    The OSMlanduse source files must be placed in `data/osmlu/downloaded` as country-level .tif files.
    The QGIS class legend must be in the `classification_and_style` subdirectory.
    Data can be downloaded from
        https://heidata.uni-heidelberg.de/dataset.xhtml?persistentId=doi:10.11588/data/IUTCDN
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    parser.add_argument("--workers", "-w", type=int, default=1, help="Number of station worker processes; 1 runs without a pool (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    cfg = read_config(args.config)

    # determine the shared data directory
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # determine input / output directories
    input_dir = data_dir / "osmlu"
    out_dir = input_dir / "rasterized"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load raster metadata and class definitions once for all stations.
    downloaded_dir = input_dir / "downloaded"
    source_file_data = get_sourcefile_metadata([downloaded_dir])
    class_legend = read_class_legend(downloaded_dir / "classification_and_style" / "qgis_osmlanduse_classes_colormap.clr")

    # raster configuration
    raster_bbox = polygon_to_bbox(cfg["spatial_polygon"])
    raster = streetscale_raster(raster_bbox, cfg["raster"]["resolution"])
    raster_extent = cfg["raster"]["extent"]

    # use station coordinates from the merged EEA dataset
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")

    # Configure the partial function executed by individual workers
    worker_fn = partial(
        process_station, source_file_data=source_file_data, class_legend=class_legend, out_dir=out_dir,
    )

    # Determine each station's raster
    station_rasters = (
        (station, subselect_raster_at_center(raster, target_lon, target_lat, raster_extent))
        for station, target_lat, target_lon in zip(stations, latitudes.values, longitudes.values)
    )

    # Process all stations
    started = monotonic()
    use_mp = args.workers > 1
    if use_mp:
        worker_pool = get_context("spawn").Pool(args.workers)
    else:
        worker_pool = nullcontext()

    with worker_pool as pool:
        if use_mp:
            results = pool.imap_unordered(worker_fn, station_rasters)
        else:
            results = map(worker_fn, station_rasters)

        # Report completed station files from the main process.
        total = len(stations)
        for i, output_path in enumerate(results, start=1):
            print(f"ETA {estimate_eta(started, i, total)} | [{i}/{total}] {output_path}")


if __name__ == "__main__":
    main()
