#!/usr/bin/env python3

import argparse
import shlex
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from time import monotonic

# todo all scripts in the project are not aligned with respect to "--force" option. Should be the same for all...

SCRIPT_DIR = Path(__file__).parent

# Define all steps of the pipeline
STEPS = (
    # all downloads
    "download_eea",
    "download_era5",
    "download_cams_glob_ant",
    "download_copernicus_dem",
    "download_osm"

    # EEA processing
    "index_eea",
    "process_eea",
    "concat_eea",

    # ERA5 processing
    "process_era5",

    # CAMS-GLOB-ANT processing
    "process_cams_glob_ant",

    # CORSO processing
    "process_corso",

    # OSMlanduse
    "process_osmlu"
    
    # OSM
    "pbg_to_gpkg"
    "collect_gpkg_road_types"
    "crop_and_rasterize_osm"
    "assemble_geocubes"
)

# Define which steps use multiprocessing
WORKER_STEPS = {"process_eea", "concat_eea", "process_osmlu", "crop_and_rasterize_osm", "assemble_geocubes"}

def main():
    """
    Run the full data preparation pipeline.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml",
        help="Config file passed to every step (default: config.toml beside this script)",
    )
    parser.add_argument(
        "--from-step", choices=STEPS, default=STEPS[0],
        help="Start at this step, assuming earlier outputs already exist",
    )
    parser.add_argument(
        "--workers", "-w", type=int,
        help="Worker processes for multiprocessing steps (omit to use their defaults)",
    )
    args = parser.parse_args()
    worker_args = []
    if args.workers is not None:
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        worker_args = ["--workers", str(args.workers)]

    # determine which steps will be run
    steps = STEPS[STEPS.index(args.from_step):]

    # check script paths
    for step in steps:
        if not (SCRIPT_DIR / f"{step}.py").is_file():
            parser.error(f"Pipeline script not found: {step}.py")

    # keep track of the individual steps' runtimes
    pipeline_start_time = monotonic()
    timings = []
    exit_code = 0

    # iterate over individual steps of the pipeline and execute the corresponding scripts
    for e, step in enumerate(steps, start=1):
        print(f"[{e}/{len(steps)}] {step}")
        command = [sys.executable, SCRIPT_DIR / f"{step}.py", "--config", args.config]
        if step in WORKER_STEPS:
            command.extend(worker_args)
        step_start_time = monotonic()
        status = "completed"

        try:
            # stream each script's output directly and stop on the first failure.
            subprocess.run(command, check=True)

        except subprocess.CalledProcessError as error:
            status = "failed"
            print(
                f"{step} failed with exit code {error.returncode} after {monotonic() - step_start_time:.1f} s.\n"
                "After resolving the error, resume with:\n"
                + shlex.join([
                    sys.executable, str(Path(__file__).resolve()),
                    "--config", str(args.config), "--from-step", step,
                    *worker_args,
                ]),
                file=sys.stderr,
            )
            exit_code = error.returncode
            break

        except KeyboardInterrupt:
            status = "interrupted"
            print(f"\nPipeline interrupted during {step}.", file=sys.stderr)
            exit_code = 130
            break

        finally:
            # also record time spent on a failed or interrupted step
            step_duration = monotonic() - step_start_time
            timings.append((step, step_duration, status))

        print(f"Completed {step} in {step_duration:.1f}s")

    # summarize the steps
    total_duration = monotonic() - pipeline_start_time
    print("\nRuntime summary:")
    for step, duration, status in timings:
        print(f"  {step:<25} {str(timedelta(seconds=round(duration))):>10}  {status}")
    print(f"  {'Total elapsed':<25} {str(timedelta(seconds=round(total_duration))):>10}")

    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
