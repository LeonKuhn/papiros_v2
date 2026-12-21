import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from assemble_tabular_dataset import compute_temporal_features
from shared import read_inference_config, requested_hours

SCRIPT_DIR = Path(__file__).parent


def assemble_tabular_timestep(mapping, time):
    """
    Return the street-scale tabular predictors for one UTC timestamp.
    Load the spatial mapping once and reuse it for each timestep.

        mapping = xr.load_dataset("inference/berlin/spatial_mapping.nc")
        tabular = assemble_tabular_timestep(mapping, "2025-05-01T12:00")

    All spatial variables have dimensions (longitude, latitude). The timestamp
    and calendar year are scalars shared by the entire raster.
    """

    # the source paths are relative to the directory containing spatial_mapping.nc
    inference_dir = Path(mapping.encoding["source"]).parent
    time = np.datetime64(time)
    grid = xr.Dataset(coords=mapping.coords).assign_coords(time=[time])
    tabular = grid.isel(time=0)

    # use the same variable prefixes as in the training dataset
    prefixes = {"era5": "era5", "era5_land": "era5", "cams_glob_ant": "cams_glob_ant",
                "tropomi": "satellite", "modis": "satellite"}
    for name, prefix in prefixes.items():
        # skip products that were not selected for this domain
        if f"{name}_file" not in mapping.attrs:
            continue

        # the saved indices depend on the order of the native grid coordinates
        axes = {"x": "x", "y": "y"} if name == "modis" else {"longitude": "lon", "latitude": "lat"}
        path = inference_dir / mapping.attrs[f"{name}_file"]
        with xr.open_dataset(path) as source:
            indices = {}
            for axis, short in axes.items():
                index = mapping[f"{name}_{short}_index"]
                if not np.array_equal(source[axis].values, np.atleast_1d(index.attrs["source_coordinates"])):
                    raise ValueError(f"{axis} coordinates changed in {path}. Regenerate the spatial mapping.")
                indices[axis] = index.variable

            # load only the requested hour, before expanding the native grid
            timestep = source.sel(time=time).load()

        # use only the values and variable metadata, keeping the street-scale coordinates
        for variable, field in timestep.data_vars.items():
            tabular[f"{prefix}_{variable}"] = field.variable.isel(indices)

    # calculate the phases at the street-scale coordinates using the training function
    temporal = compute_temporal_features(grid).isel(time=0).load()
    for name, field in temporal.data_vars.items():
        tabular[name] = field.broadcast_like(mapping) if field.ndim else field

    return tabular.transpose("longitude", "latitude")


def main():
    """
    Run PAPIROS inference.

    Mapping to the street-scale grid and computation of temporal indicators happens on-the-fly.
    """

    # read the inference config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config_inference.toml")
    cfg = read_inference_config(parser.parse_args().config)

    # load the spatial mapping for the selected domain
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "inference")
    mapping = xr.load_dataset(data_dir / cfg["domain"] / "spatial_mapping.nc")

    # todo for now, we only produce one time step to inspect it in the debugger. later, this code should continue with the PAPIROS prediction pipeline.
    # assemble the first UTC hour selected by the date, month and hour settings
    tabular = assemble_tabular_timestep(mapping, time=requested_hours(cfg)[0])
    print(tabular)

if __name__ == "__main__":
    main()