#!/usr/bin/env python3

import argparse
from datetime import timedelta
from pathlib import Path
from time import monotonic

import ee
import numpy as np
import pandas as pd
import xarray as xr

from shared import read_config, read_station_locations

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

    3. Set EE_PROJECT above to your Cloud project ID or override it for a single run with
       `python download_satellite_gee.py --project YOUR_PROJECT_ID`.

    Before downloading, prepare data/eea/eea.nc and set date_start, date_end, spatial_polygon
    and the requested bands under [satellite_gee.tropomi] and [satellite_gee.modis] in config.toml.
    """

    # parse arguments and load config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file")
    parser.add_argument("--project_id", required=True, help="Google Cloud project ID for Earth Engine")
    args = parser.parse_args()
    cfg = read_config(args.config)

    # determine the output directory and requested months
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")
    output_dir = data_dir / "satellite_gee"
    date_start = cfg["date_start"]
    date_end = cfg["date_end"]
    months = [
        (max(date_start, month.start_time.date()), min(date_end, month.end_time.date()))
        for month in pd.period_range(date_start, date_end, freq="M")
    ]

    # use the station coordinates and station order from the merged EEA dataset
    stations, latitudes, longitudes = read_station_locations(data_dir / "eea" / "eea.nc")
    coords = xr.Dataset(coords={"station": stations, "latitude": latitudes, "longitude": longitudes})

    # reuse saved credentials or prompt for read-only access
    ee.Authenticate(scopes=[EE_AUTHENTICATE_URL])
    ee.Initialize(project=args.project_id)

    # create one Earth Engine point per station, including stations sharing a pixel
    region = ee.Geometry.Polygon([cfg["spatial_polygon"]], proj=CRS, geodesic=False)
    points = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"index": i})
        for i, (lon, lat) in enumerate(zip(longitudes.values, latitudes.values))
    ])

    # collect pending disk batches across all products
    pending_disk_batches = []
    for instrument, products in cfg["satellite_gee"].items():
        for product, variables in products.items():
            bands = [variable["name"] for variable in variables]

            # create output folder for the required data
            (output_dir / product).mkdir(parents=True, exist_ok=True)

            # select collection and projection of the requested data
            if instrument == "tropomi":
                collection = ee.ImageCollection(f"{TROPOMI_PREFIX}/OFFL/L3_{product.upper()}")
                projection = dict(crs=CRS, crsTransform=[RESOLUTION, 0, -180, 0, -RESOLUTION, 90])
            else:
                collection = ee.ImageCollection(f"{MODIS_PREFIX}/{product}_GRANULES")
                projection = dict(crs=collection.first().select(bands[0]).projection())

            collection = collection.filterBounds(region)

            # retain the product's collection and projection for each pending batch
            pending = get_pending_disk_batches(output_dir, product, bands, months, coords, FETCH_BATCH_DAYS[instrument])
            for missing, disk_batch in pending:
                pending_disk_batches.append((disk_batch[0][0], instrument, product, collection, projection, missing, disk_batch))

    # process the earliest dates first, keeping configuration order for equal start dates
    pending_disk_batches.sort(key=lambda batch: batch[0])
    for start, instrument, product, collection, projection, missing, disk_batch in pending_disk_batches:
        end = disk_batch[-1][1]
        period = f"{start:%Y-%m}" if len(disk_batch) == 1 else f"{start:%Y-%m} to {end:%Y-%m}"
        print(f"Fetching '{product}' for {period}: {missing}")

        # time the entire disk batch
        started = monotonic()

        # include the last day of the disk batch
        disk_ds = assemble_disk_batch(collection, missing, region, points, projection, start, end + ONE_DAY, instrument, len(stations))

        # save to disk
        save_disk_batch(disk_ds, disk_batch, coords, output_dir, product)
        print(f"Completed disk batch in {monotonic() - started:.1f} s")


if __name__ == "__main__":
    main()
