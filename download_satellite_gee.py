#!/usr/bin/env python3

import argparse
from datetime import timedelta
from pathlib import Path
from time import monotonic

import ee
import numpy as np
import xarray as xr
from rasterio.warp import transform, transform_bounds

from shared import read_config, read_station_locations, requested_hours

SCRIPT_DIR = Path(__file__).parent
TROPOMI_PREFIX = "COPERNICUS/S5P"
MODIS_PREFIX = "MODIS/061"
EE_AUTHENTICATE_URL = "https://www.googleapis.com/auth/earthengine.readonly"
CRS = "EPSG:4326"
RESOLUTION = 0.01
NODATA = -999999  # Exactly representable in Earth Engine integer and floating-point bands.
ONE_DAY = timedelta(days=1)
FETCH_BATCH_DAYS = {"tropomi": 3 * 31, "modis": 12}  # Maximum days per Earth Engine request


def get_pending_disk_batches(output_dir, product, bands, months, coords, fetch_batch_days):
    """
    Determine, which disk batches have been downloaded already, and which are still pending.
    """

    disk_batches = []

    # identify missing variables for each month
    for first, last in months:
        missing = []
        for band in bands:
            output_fn = output_dir / product / f"{band}_{first:%Y-%m}.nc"
            if not output_fn.exists():
                missing.append(band)
                continue

            # If the data appears to be downloaded already, check that its coordinates match the requested coordinates
            with xr.open_dataset(output_fn) as ds:

                if not ds[["station", "latitude", "longitude"]].equals(coords):
                    # If spatial coordinates are not matching: Throw an error
                    raise ValueError(f"Different station coordinates in {output_fn}")

                if ds.date_start != first.isoformat() or ds.date_end != last.isoformat():
                    # If temporal coordinates are not matching: Re-download
                    missing.append(band)

        # combine months only when they fit in one fetch batch
        if not missing:
            continue
        if disk_batches:
            previous_bands, disk_batch = disk_batches[-1]
            consecutive = disk_batch[-1][1] + ONE_DAY == first
            total_days = (last - disk_batch[0][0]).days + 1
            if consecutive and missing == previous_bands and total_days <= fetch_batch_days:
                disk_batch.append((first, last))
                continue
        disk_batches.append((missing, [(first, last)]))

    return disk_batches


def fetch_batch(collection, bands, region, points, projection, start, stop, instrument):
    """
    Download one fetch batch in a single Earth Engine request.
    """

    # send the scene metadata once and refer to it by index for each observation
    scenes = collection.filterDate(start.isoformat(), stop.isoformat()).select(bands).sort("system:index")
    ids = scenes.aggregate_array("system:index")

    def orbital_image(image):
        # keep a scene if any band is valid and mark missing values separately
        index = ee.Image.constant(ids.indexOf(image.get("system:index"))).toDouble().rename("scene_index")
        valid = image.mask().reduce(ee.Reducer.max())

        return image.toDouble().unmask(NODATA).addBands(index).updateMask(valid)

    # include a placeholder for cells and months without observations
    names = bands + ["scene_index"]
    dummy = ee.Image.constant([NODATA] * len(names)).rename(names).toDouble()
    images = scenes.map(orbital_image).merge(ee.ImageCollection([dummy]))
    samples = images.toArray().clip(region).reduceRegions(collection=points, reducer=ee.Reducer.first(), tileScale=8, **projection)

    # download the station observations and corresponding scene metadata together
    rows = samples.reduceColumns(ee.Reducer.toList(2, 1), ["index", "first"]).get("list")
    result = {"rows": rows, "scene_id": ids,
              "scene_start": scenes.aggregate_array("system:time_start"),
              "scene_end": scenes.aggregate_array("system:time_end")}

    # TROPOMI data has `orbits`, while MODIS has `platform` (T = Terra, A = Aqua)
    if instrument == "tropomi":
        result["orbit"] = scenes.aggregate_array("ORBIT")
    else:
        result["platform"] = scenes.aggregate_array("SATELLITE")

    return ee.Dictionary(result).getInfo()


def fetch_batch_to_ds(result, bands, station_count):
    """
    Convert an Earth Engine response to an xarray Dataset with one observation per station and scene.
    """

    # remove placeholder rows and restore the original station order
    observations = {i: [row for row in rows if row[-1] >= 0] for i, rows in result.pop("rows") if rows}
    records = [observations.get(index, []) for index in range(station_count)]
    values = np.asarray([row for group in records for row in group], dtype="float64").reshape(-1, len(bands) + 1)
    values[values == NODATA] = np.nan
    data = {band: ("observation", values[:, i]) for i, band in enumerate(bands)}

    # attach the scene metadata to each station observation
    station_index = np.repeat(np.arange(station_count, dtype="int32"), list(map(len, records)))
    scene_index = values[:, -1].astype(int)
    coords = {"station_index": ("observation", station_index)}
    for name, metadata in result.items():
        dtype = "datetime64[ms]" if name in ("scene_start", "scene_end") else None
        coords[name] = ("observation", np.asarray(metadata, dtype=dtype)[scene_index])

    return xr.Dataset(data, coords=coords)


def assemble_disk_batch(collection, bands, region, points, projection, start, stop, instrument, station_count):
    """
    Download and combine one or more fetch batches into a dataset for a single disk batch.
    """

    parts = []

    def fetch_interval(start, end):
        """
        Function that requests a specific interval (from `first` to `end`) within a fetch_batch.

        Essentially a wrapper around `fetch_batch`, but with error tracing that automatically reduces the batch size for individual
        requests that lead to a computation timeout.
        """

        print(f"Fetching {start} through {end - ONE_DAY}")

        # try fetching the full batch with `fetch_batch`
        try:
            batch = fetch_batch(collection, bands, region, points, projection, start, end, instrument)
        except ee.EEException as error:

            # If an error occurs that is not time-out related: raise it
            if "Computation timed out" not in str(error):
                raise

            # If a time-out error occurs on a single day request: raise it and inform the user
            if end - start == ONE_DAY:
                error.add_note(f"Single-day {instrument} request timed out for {start}.")
                raise

            # Otherwise, try again with half the fetch size.
            midpoint = start + timedelta(days=(end - start).days // 2)
            print(f"Computation timed out. Splitting the request at {midpoint}.")
            fetch_interval(start, midpoint)
            fetch_interval(midpoint, end)

            return

        # Resolve scene indices within their original response before combining intervals.
        parts.append(fetch_batch_to_ds(batch, bands, station_count))

    # Earth Engine excludes the end date, so adjacent intervals share a boundary.
    step = timedelta(days=FETCH_BATCH_DAYS[instrument])
    while start < stop:
        boundary = min(start + step, stop)
        fetch_interval(start, boundary)
        start = boundary

    if len(parts) == 1:
        return parts[0]

    return xr.concat(parts, dim="observation").sortby(["station_index", "scene_id"])


def save_disk_batch(observations, disk_batch, coords, output_dir, product):
    """
    Split a disk batch into one NetCDF per month and variable.
    """

    units = {"sensor_altitude": "m", "cloud_height": "m", "tropopause_pressure": "Pa",
             "cloud_top_pressure": "Pa", "cloud_base_pressure": "Pa", "cloud_base_height": "m", "Injection_Height": "m"}

    # split the observations by UTC month
    for first, last in disk_batch:
        times = observations.scene_start
        in_month = (times >= np.datetime64(first)) & (times < np.datetime64(last + ONE_DAY))
        for band, values in observations.data_vars.items():
            # each band has its own mask even within the same scene
            valid = in_month & values.notnull()
            dtype = "uint16" if band == "AOD_QA" else "float32"
            ds = values.isel(observation=valid).astype(dtype).to_dataset().assign_coords(coords.coords)
            ds.attrs.update(date_start=first.isoformat(), date_end=last.isoformat(), value_encoding="gee_raw")

            # assign units before writing the unscaled observations
            unit = "degrees" if band.lower().endswith("_angle") else "1"
            if band == "Scattering_Angle":
                unit = "count"
            elif "column_number_density" in band and not band.endswith("_amf"):
                unit = "mol m-2"
            ds[band].attrs["units"] = units.get(band, unit)
            ds.scene_start.attrs["long_name"] = "Earth Engine scene start time (UTC)"
            ds.scene_end.attrs["long_name"] = "Earth Engine scene end time (UTC)"

            # rename the temporary file only after the NetCDF has been written
            output_fn = output_dir / product / f"{band}_{first:%Y-%m}.nc"
            temporary_fn = output_fn.with_suffix(".nc.part")
            encoding = {band: {"zlib": True, "complevel": 1}}
            ds.to_netcdf(temporary_fn, engine="netcdf4", encoding=encoding)
            temporary_fn.replace(output_fn)
            print(f"Saved {output_fn} ({ds.sizes['observation']} observations)")


def satellite_grid(instrument, bbox, projection):
    """
    Return the native instrument grids (at pixel centres) covering a bbox, including pixels cut by its edges.
    """

    # TROPOMI uses the same geographic grid as during download for training data
    if instrument == "tropomi":
        dx, _, x0, _, dy, y0 = projection["crsTransform"]
        west, south, east, north = bbox
        crs = CRS

    # MODIS uses a sinusoidal grid on a sphere. Read the pixel size and origin from GEE.
    else:
        info = projection["crs"].getInfo()
        if info["crs"] != "SR-ORG:6974":
            raise ValueError(f"Unexpected MODIS projection: {info['crs']}")
        crs = "+proj=sinu +R=6371007.181 +units=m +no_defs"
        dx, _, x0, _, dy, y0 = info["transform"]
        west, south, east, north = transform_bounds(CRS, crs, *bbox)

    # include both boundary pixels and keep the original north-to-south order
    columns = np.floor((np.array([west, east]) - x0) / dx).astype(int)
    rows = np.floor((np.array([north, south]) - y0) / dy).astype(int)
    x = x0 + (np.arange(columns[0], columns[1] + 1) + 0.5) * dx
    y = y0 + (np.arange(rows[0], rows[1] + 1) + 0.5) * dy

    if instrument == "tropomi":
        grid = xr.Dataset(coords={"latitude": y, "longitude": x})

    # MODIS longitude varies with latitude, so keep two geographic coordinates per cell
    else:
        xx, yy = np.meshgrid(x, y)
        lon, lat = transform(crs, CRS, xx.ravel(), yy.ravel())
        grid = xr.Dataset(coords={"y": y, "x": x})
        grid.coords["latitude"] = (("y", "x"), np.reshape(lat, xx.shape))
        grid.coords["longitude"] = (("y", "x"), np.reshape(lon, xx.shape))
        grid.x.attrs["units"] = grid.y.attrs["units"] = "m"

    grid.latitude.attrs["units"] = "degrees_north"
    grid.longitude.attrs["units"] = "degrees_east"

    return grid.assign_attrs(requested_bbox=bbox, crs=crs)


def flattened_grid_coords(grid):
    """
    Flatten the satellite grid into a list of pixel centre coordinates.

    The dimension `station` is also used for inference data download, for compatibility with the existing
    downloading and processing functions. During inference, each 'station'
    represents a satellite pixel rather than a monitoring station.
    """

    latitude, longitude = xr.broadcast(grid.latitude, grid.longitude)
    return xr.Dataset(coords={"station": np.arange(latitude.size), "latitude": ("station", latitude.values.ravel()),
                              "longitude": ("station", longitude.values.ravel())})


def main():
    """
    Download TROPOMI and MODIS observations at the indexed EEA station locations.
    Save one NetCDF per month and variable in the corresponding product directory.

    The script uses batch logic to download and store disks.
    `fetch_batches` are the intervals requested from GEE. Timeouts split an interval down to a single day.
    `disk_batches` are the batches, in which data is collected before it is saved in monthly chunks.

    A disk batch spans at least one month (if FETCH_BATCH_DAYS <= 1 month) and possibly multiple months (if FETCH_BATCH_DAYS > 1 month)
    but data is nonetheless stored monthly.

    Google Earth Engine (GEE) setup
    1. Use a Google account with access to a Google Cloud project registered for Earth Engine.
       If setting up a new project, enable the Earth Engine API and complete registration.
       For eligible noncommercial research, the Community tier is free.
       https://developers.google.com/earth-engine/guides/access

    2. On first run, an authentication window should open, where you log into your Google Cloud project.
       Credentials should be stored for future usage.

    3. Pass your Google Cloud project ID with
       `python download_satellite_gee.py --project_id YOUR_PROJECT_ID`.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    parser.add_argument("--project_id", required=True, help="Google Cloud project ID for Earth Engine")
    args = parser.parse_args()
    cfg = read_config(args.config)

    # read the station locations in EEA order
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    locations = read_station_locations(data_dir / "eea" / "eea.nc")

    download_satellite_gee(cfg, data_dir, args.project_id, station_locations=locations)


def download_satellite_gee(cfg, data_dir, project_id, *, station_locations=None, bbox=None):
    """
    Download observations at the EEA stations or at each native satellite pixel centre.
    """

    # `station_locations` and `bbox` are mutually exclusive, but one must be set
    if (station_locations is None) == (bbox is None):
        raise ValueError("Provide either station_locations or bbox, but not both.")

    # select and create output directory
    output_dir = data_dir / "satellite_gee"
    output_dir.mkdir(parents=True, exist_ok=True)
    periods = requested_hours(cfg).to_period("M").unique()

    # Note: inference needs complete calendar months for daily and monthly imputation,
    # regardless of the temporal ranges defined in the inference config
    months = [(month.start_time.date(), month.end_time.date()) for month in periods]

    # for downloading of training data
    if station_locations is not None:
        stations, latitudes, longitudes = station_locations
        coords = xr.Dataset(coords={"station": stations, "latitude": latitudes, "longitude": longitudes})
        months = [(max(first, cfg["date_start"]), min(last, cfg["date_end"])) for first, last in months]

    # initialise Earth Engine only when a projection or a download is needed
    initialized = False
    pending_disk_batches = []

    # Iterate over instruments
    # products from the same instrument share their grid and sampling points
    # Note: TROPOMI and MODIS use different grids!
    for instrument, products in cfg["satellite_gee"].items():

        # For inference data
        # Since we are not sampling at individual stations here, we must preserve the datasets' grids as well
        if bbox is not None:
            grid_fn = output_dir / f"{instrument}_grid.nc"
            coords = None
            if grid_fn.exists():
                grid = xr.load_dataset(grid_fn)
                if not np.array_equal(grid.requested_bbox, bbox):
                    raise ValueError(f"Different bbox in {grid_fn}. Use a separate domain name.")

                coords = flattened_grid_coords(grid)  # These are the coordinates that will be requested

        # Iterate over the products and their variables
        points = None  # lazily determine points, at which the data is requested
        for product, variables in products.items():
            bands = [variable["name"] for variable in variables]
            (output_dir / product).mkdir(parents=True, exist_ok=True)

            # use the saved coordinates to check, if the current product is pending.
            if coords is not None:
                pending = get_pending_disk_batches(output_dir, product, bands, months, coords, FETCH_BATCH_DAYS[instrument])
                if not pending:
                    continue

            # if GEE is not initialized, do it now
            if not initialized:
                if not project_id:
                    raise ValueError("Supply --project_id for Earth Engine downloads")
                ee.Authenticate(scopes=[EE_AUTHENTICATE_URL])
                ee.Initialize(project=project_id)
                initialized = True

            # The download for training data and for inference data use the same sampling grids
            if instrument == "tropomi":
                collection = ee.ImageCollection(f"{TROPOMI_PREFIX}/OFFL/L3_{product.upper()}")
                projection = dict(crs=CRS, crsTransform=[RESOLUTION, 0, -180, 0, -RESOLUTION, 90])
            else:
                collection = ee.ImageCollection(f"{MODIS_PREFIX}/{product}_GRANULES")
                projection = dict(crs=collection.first().select(bands[0]).projection())

            # when downloading inference data, compute the datasets' native grids and save them as well
            if coords is None:
                grid = satellite_grid(instrument, bbox, projection)
                grid.to_netcdf(grid_fn)
                coords = flattened_grid_coords(grid)

                pending = get_pending_disk_batches(output_dir, product, bands, months, coords, FETCH_BATCH_DAYS[instrument])

            # include the centres of cells cut by the edges of the bbox
            # `points` is lazily populated here
            if points is None:

                # for inference
                if bbox is not None:
                    west, east = coords.longitude.min().item(), coords.longitude.max().item()
                    south, north = coords.latitude.min().item(), coords.latitude.max().item()
                    margin = 2 * RESOLUTION
                    region = ee.Geometry.Rectangle([west - margin, south - margin, east + margin, north + margin], geodesic=False)

                # for training data
                else:
                    region = ee.Geometry.Polygon([cfg["spatial_polygon"]], proj=CRS, geodesic=False)

                points = ee.FeatureCollection([
                    ee.Feature(ee.Geometry.Point([lon, lat]), {"index": i})
                    for i, (lon, lat) in enumerate(zip(coords.longitude.values, coords.latitude.values))
                ])

            collection = collection.filterBounds(region)
            for missing, disk_batch in pending:
                pending_disk_batches.append((disk_batch[0][0], instrument, product, collection, projection,
                                             missing, disk_batch, region, points, coords))

    # process the earliest dates first, keeping configuration order for equal start dates
    pending_disk_batches.sort(key=lambda batch: batch[0])
    for start, instrument, product, collection, projection, missing, disk_batch, region, points, coords in pending_disk_batches:
        end = disk_batch[-1][1]
        period = f"{start:%Y-%m}" if len(disk_batch) == 1 else f"{start:%Y-%m} to {end:%Y-%m}"
        print(f"Fetching '{product}' for {period}: {missing}")

        # time the entire disk batch
        started = monotonic()

        # include the last day of the disk batch
        disk_ds = assemble_disk_batch(collection, missing, region, points, projection, start, end + ONE_DAY, instrument, coords.sizes["station"])

        # save to disk
        save_disk_batch(disk_ds, disk_batch, coords, output_dir, product)
        print(f"Completed disk batch in {monotonic() - started:.1f} s")


if __name__ == "__main__":
    main()
