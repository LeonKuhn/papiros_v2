#!/usr/bin/env python3

import argparse
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from rasterio.warp import transform
from shapely.geometry import box

from assemble_geocubes import assemble_geocube
from crop_and_rasterize_osm import crop_station, raster_bounds, rasterize_station
from download_cams_glob_ant import download_cams_glob_ant
from download_copernicus_dem import download_dem_on_grid, get_oauth
from download_era5 import download_era5
from download_satellite_gee import download_satellite_gee
from process_cams_glob_ant import process_cams_glob_ant
from process_corso import read_corso, rasterize_emissions
from process_era5 import process_era5
from process_osmlu import get_sourcefile_metadata, read_osmlu, resample_osmlu
from process_satellite_gee import process_satellite_gee_inference
from shared import read_inference_config, requested_hours, streetscale_raster

SCRIPT_DIR = Path(__file__).parent


def create_inference_geocubes(cfg, inference_dir):
    """
    Generates the required yearly geocubes, as requested in `config_inference.toml`.
    If `use_single_year` is used, only the geocube of that specific year is generated.

    Includes spatial padding (half of `raster.extent` in `config.toml`).
    Saves the cropped OSM GeoPackage alongside each geocube.
    """

    # determine and create output directory
    data_dir = cfg["training_data_dir"]
    output_dir = inference_dir / "geocubes"
    output_dir.mkdir(parents=True, exist_ok=True)

    # determine, for which years the geocubes must be produced
    hours = requested_hours(cfg)
    year = cfg["osm"].get("use_single_year")
    years = [year] if year is not None else hours.year.unique()

    # Use the exact pixel centres used in the spatial mapping
    resolution = cfg["raster"]["resolution"]
    lon, lat = streetscale_raster(cfg["bbox"], resolution)
    padding = round(cfg["raster"]["extent"] / (2 * resolution))
    offsets = np.arange(1, padding + 1) * resolution
    longitude = np.r_[lon[0, 0] - offsets[::-1], lon[0], lon[0, -1] + offsets]
    latitude = np.r_[lat[0, 0] - offsets[::-1], lat[:, 0], lat[-1, 0] + offsets]
    bounds = raster_bounds(longitude, latitude)

    # Download Copernicus DEM once for this grid
    dem_fn = inference_dir / "copernicus_dem.nc"
    if not dem_fn.exists():
        print(f"Downloading {dem_fn}")
        download_dem_on_grid(longitude, latitude, dem_fn, oauth=get_oauth())
    dem = xr.load_dataset(dem_fn)
    if not np.array_equal(dem.longitude, longitude) or not np.array_equal(dem.latitude, latitude):
        raise ValueError(f"Different grid in {dem_fn}. Use a separate domain name.")

    # Process OSMlanduse data
    metadata = get_sourcefile_metadata([data_dir / "osmlu" / "downloaded"])
    osmlu = resample_osmlu(read_osmlu(bounds, metadata), longitude, latitude)
    if not osmlu.land_use.values.any():
        raise ValueError(f"No OSMlanduse data found for {bounds}")

    # Process CORSO emissions
    variables = cfg["corso"]["variables"]
    points = read_corso(data_dir / "corso" / cfg["corso"]["filename"], variables, box(*bounds))
    corso = rasterize_emissions(points, longitude, latitude, variables)

    # OSM processing:
    # Locate the OSM geopackage files.
    # These are assumed to exist in the data directory used during training data generation.
    osm_gpkg_filenames = {}
    for year in years:
        snapshot = date(int(year), 1, 1)
        fn = data_dir / "osm" / f"europe-{snapshot:%y%m%d}.gpkg"
        if not fn.is_file():
            raise FileNotFoundError(f"Missing OSM snapshot for {year}: {fn}")
        osm_gpkg_filenames[year] = fn

    # Crop and rasterize the Europe-wide GeoPackage for each year
    for year, fn in osm_gpkg_filenames.items():

        # Final output filename of this year's geocube
        output_fn = output_dir / f"{year}.nc"
        print(f"Creating {output_fn}")

        # Keep the cropped GeoPackage alongside the geocube
        tile = output_fn.with_suffix(".gpkg")
        warnings = Counter()
        crop_station(fn, tile, tuple(str(edge) for edge in bounds), warnings)

        # Only the rasterized OSM data are temporary
        with TemporaryDirectory(dir=output_dir) as temp_dir:
            osm_fn = Path(temp_dir) / "osm.nc"
            rasterize_station(tile, osm_fn, longitude, latitude, warnings)  # rasterize cropped data
            for (stage, message), count in warnings.items():
                print(f"{stage} ({count}): {message}")

            # Final assembly of this year's geocube
            # Load the rasterized OSM data from its temporary file
            with xr.open_dataset(osm_fn) as osm:
                geocube = assemble_geocube(osm, dem, osmlu, corso, cfg["osm"]["street_groups"], cfg["osmlu"]["land_use_groups"])
                geocube.attrs.update(osm_year=year, requested_bbox=cfg["bbox"], padding_pixels=padding)

                temporary_fn = Path(temp_dir) / output_fn.name
                encoding = {name: {"zlib": True, "complevel": 4} for name in geocube.data_vars}

                # Write geocube
                geocube.to_netcdf(temporary_fn, engine="netcdf4", encoding=encoding)
                temporary_fn.replace(output_fn)


def create_spatial_mapping(cfg, inference_dir):
    """
    Save the indices of the nearest source grid cell for each street-scale pixel.
    The same indices can be used across all timesteps during inference.

    Example: map ERA5 boundary layer height at the first available hour to the street-scale raster.

        mapping = xr.load_dataset(inference_dir / "spatial_mapping.nc")
        with xr.open_dataset(inference_dir / mapping.attrs["era5_file"]) as era5:
            blh = era5.blh.isel(time=0).load()

        # select the nearest ERA5 value for each street-scale pixel
        raster = blh.isel(longitude=mapping.era5_lon_index.values, latitude=mapping.era5_lat_index.values)

        # replace the ERA5 cell centres with the street-scale coordinates
        raster = raster.assign_coords(mapping.coords).transpose("longitude", "latitude")
    """

    # use the same raster resolution as during preparation of the training data
    resolution = cfg["raster"]["resolution"]
    lon, lat = streetscale_raster(cfg["bbox"], resolution)
    longitude, latitude = lon[0], lat[:, 0]

    # `mapping` is an xarray dataset that contains the mapping (will contain one variable for every variable in the tabular dataset)
    mapping = xr.Dataset(coords={"longitude": longitude, "latitude": latitude})
    mapping.longitude.attrs["units"] = "degrees_east"
    mapping.latitude.attrs["units"] = "degrees_north"
    mapping.attrs.update(requested_bbox=cfg["bbox"], resolution=resolution)

    # `grids` holds the different grids of each data product (e.g. ERA5, ERA5-land, ...)
    grids = {}

    # First, we associate each product with its filename in the inference files.
    # e.g. inference/<domain>/era5/era5_land.nc

    # ERA5
    for product, name in (("single_level", "era5"), ("land", "era5_land")):
        if cfg["era5"][f"{product}_variables"]:
            grids[name] = Path("era5") / f"era5_{product}.nc"

    # CAMS-GLOB-ANT
    version = cfg["cams_glob_ant"]["version"]
    grids["cams_glob_ant"] = Path("cams_glob_ant") / f"v{version}" / "cams_glob_ant.nc"

    # GEE satellite data
    for instrument in cfg["satellite_gee"]:
        grids[instrument] = Path("satellite_gee") / f"satellite_{instrument}.nc"

    # Now, go through each entry of `grids`, open the corresponding datafiles, and extract the grid
    for name, path in grids.items():
        with xr.open_dataset(inference_dir / path) as ds:

            # the requested_bbox of each dataset must be identical to the bbox requested in the inference config.
            if not np.array_equal(ds.attrs["requested_bbox"], cfg["bbox"]):
                raise ValueError(f"Different bbox in {path}")

            # store the source file path relative to the inference directory
            mapping.attrs[f"{name}_file"] = str(path)

            # for regularly gridded variables
            if name != "modis":
                for axis, short in (("longitude", "lon"), ("latitude", "lat")):
                    indices = ds.indexes[axis].get_indexer(mapping[axis].values, method="nearest")
                    mapping[f"{name}_{short}_index"] = (axis, indices.astype("int32"), {"source_coordinates": ds[axis].values})

            # for MODIS (sinusidal grid)
            else:
                crs = ds.attrs["crs"]
                x_per_degree, y = transform("EPSG:4326", crs, np.ones_like(latitude), latitude)
                x = longitude[:, None] * np.asarray(x_per_degree)
                columns = ds.indexes["x"].get_indexer(x.ravel(), method="nearest")
                rows = ds.indexes["y"].get_indexer(y, method="nearest")
                mapping["modis_x_index"] = (("longitude", "latitude"), columns.reshape(x.shape).astype("int32"),
                                            {"source_coordinates": ds.x.values})
                mapping["modis_y_index"] = ("latitude", rows.astype("int32"), {"source_coordinates": ds.y.values})
                mapping.attrs["modis_crs"] = crs

    # publish the mapping only once all grids have been processed
    output_fn = inference_dir / "spatial_mapping.nc"
    temporary_fn = output_fn.with_suffix(".nc.part")
    encoding = {name: {"zlib": True, "complevel": 4} for name in mapping.data_vars}
    mapping.to_netcdf(temporary_fn, engine="netcdf4", encoding=encoding)

    temporary_fn.replace(output_fn)
    print(f"Saved spatial mapping to {output_fn}")


def main():
    """
    Download and process PAPIROS inference data within a geographical bbox.

    The individual datasets are stored in their own respective files.
    An additional file `spatial_mapping.nc` is created in the inference data folder that maps the coarse-scale datasets
    to the street-scale raster coordinates.

    Geocubes cover the full domain.

    Temporal indicators are produced on the fly in `inference.py`.
    """

    # read the inference config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config_inference.toml", help="Path to the inference TOML file")
    parser.add_argument("--project_id", help="Google Cloud project ID for new Earth Engine downloads")
    args = parser.parse_args()
    cfg = read_inference_config(args.config)

    # select the output path
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "inference")
    inference_dir = data_dir / cfg["domain"]

    # get inference bbox
    bbox = cfg["bbox"]

    # generate geocube
    create_inference_geocubes(cfg, inference_dir)

    # download ERA5 data
    download_era5(cfg, inference_dir, bbox=bbox)

    # ERA5 and ERA5-Land have different grids, so merge their variables separately
    era5_dir = inference_dir / "era5"
    for dataset_name in ("single_level", "land"):
        variables = cfg["era5"][f"{dataset_name}_variables"]
        if variables:
            files = [era5_dir / dataset_name / f"{var}.nc" for var in variables]
            process_era5(files, era5_dir / f"era5_{dataset_name}.nc")

    # share the global CAMS downloads with training and save only the selected grid here
    download_cams_glob_ant(cfg, cfg["training_data_dir"])
    process_cams_glob_ant(cfg, cfg["training_data_dir"], inference_dir, bbox=bbox)

    # download and process GEE satellite data
    download_satellite_gee(cfg, inference_dir, args.project_id, bbox=bbox)
    process_satellite_gee_inference(cfg, inference_dir)

    # prepare the spatial mapping to the street-scale inference grid
    create_spatial_mapping(cfg, inference_dir)


if __name__ == "__main__":
    main()
