#!/usr/bin/env python3

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
import json
from math import ceil, floor, log2
from pathlib import Path
from time import time
import tkinter as tk
from tkinter.scrolledtext import ScrolledText
from urllib.request import Request, urlopen

import cartopy.crs as ccrs
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.transforms import Bbox
from matplotlib.widgets import CheckButtons, PolygonSelector, RadioButtons, RectangleSelector
from shapely.geometry import LinearRing

from shared import read_config


SCRIPT_DIR = Path(__file__).resolve().parent
OSM_URL = f"https://tile.openstreetmap.org/"

class LeftClickPolygonSelector(PolygonSelector):
    # Class for polygon selection
    def ignore(self, event):
        # Reserve right-button gestures for panning while allowing hover to preview an edge.
        if event.name in ("button_press_event", "button_release_event") and event.button != MouseButton.LEFT:
            return True
        return super().ignore(event)


def visible_tiles(xlim, ylim, world, width, height):
    """
    Return the OpenStreetMap tile addresses needed to cover the visible map.

    The xlim and ylim pairs give the visible bounds in projected coordinates.
    The full map runs from -world to +world on both axes. The viewport width
    and height are in screen pixels and help determine the tile zoom level.

    Each returned address is a (zoom, column, row) tuple.
    """

    # Measure how much of the map is visible along each axis.
    x_span, y_span = xlim[1] - xlim[0], ylim[1] - ylim[0]

    # Use zoom 2 whenever either axis shows at least half the world.
    # This limits the overview to 16 tiles even on a large screen.
    zoom = 2
    if max(x_span, y_span) < world:
        # A stretched map has different scales along each axis. Use the less detailed one.
        pixels_per_unit = min(width / x_span, height / y_span)

        # Estimate how many 256-pixel tiles would span the whole world at this scale.
        # Each zoom level doubles the tiles per side, so log2 converts that count to a zoom level.
        # Round up for enough detail, then limit the result to levels 2 through 19.
        zoom = max(2, min(19, ceil(log2(2 * world * pixels_per_unit / 256))))

    # Find the number of tiles per side and the width of one tile in map units.
    count = 2 ** zoom
    size = 2 * world / count

    # Tile (0, 0) is at the northwest corner. Columns increase eastward, rows increase southward.
    # Measure row positions down from the top edge because projected y increases northward.
    # Include partly visible tiles by rounding the start down and the exclusive end up.
    # Clamp both ranges to the tile grid so views near the map edge stay in bounds.
    columns = range(max(0, floor((xlim[0] + world) / size)), min(count, ceil((xlim[1] + world) / size)))
    rows = range(max(0, floor((world - ylim[1]) / size)), min(count, ceil((world - ylim[0]) / size)))

    # Return one (zoom, column, row) address per visible tile.
    return tuple((zoom, x, y) for x in columns for y in rows)


def load_tiles(tiles):
    """
    Load the required OSM tiles to be displayed on the map
    """

    # Share the disk cache across tile requests and decode off the GUI thread.
    cache = Path.home() / ".cache" / "papiros-map-bounds"
    cache.mkdir(parents=True, exist_ok=True)

    def load_tile(tile):
        # Reuse cached images and fetch only tiles needed by this viewport.
        zoom, x, y = tile
        path = cache / f"{zoom}-{x}-{y}.png"
        if path.exists() and time() - path.stat().st_mtime < 7 * 86400:
            data = path.read_bytes()
        else:
            url = f"{OSM_URL}/{zoom}/{x}/{y}.png"
            request = Request(url, headers={"User-Agent": "papiros-map-bounds/1.0"})
            with urlopen(request, timeout=5) as response:
                data = response.read()
            path.write_bytes(data)
        return tile, imread(BytesIO(data), format="png")

    # Overlap a small number of requests so one slow tile cannot stall every download.
    with ThreadPoolExecutor(max_workers=4) as downloads:
        return dict(downloads.map(load_tile, tiles))


def start_tile_updates(figure, axes, world, is_panning):
    """
    Refresh OpenStreetMap tiles when the visible area changes.

    This outer function only runs once and creates the timer, the download worker, and the state used to track tiles.
    The inner function `update_tiles` then runs every 250 ms to handle the tile updates.
    """

    # Show tile status and attribution in the lower-right corner.
    attribution = axes.text(
        0.995, 0.007, "", transform=axes.transAxes, ha="right", va="bottom", fontsize=7, zorder=10,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
    )
    attribution.set_visible(False)

    # Poll the viewport and add downloaded tiles only from the GUI thread.
    executor = ThreadPoolExecutor(max_workers=1)
    artists = {}
    pending: Future | None = None  # The download future persists between timer ticks.
    requested = ()

    def update_tiles():
        """
        Refresh the visible map tiles on a timer tick.

        Start background downloads when the view changes, then draw completed
        tiles in the GUI while keeping the previous map visible during loading.
        """

        # The timer calls this repeatedly. Remember the active download and its tile list between calls.
        nonlocal pending, requested

        # Wait until the drag ends before requesting tiles for the new view.
        if is_panning():
            return

        # Work out which tiles cover the part of the map currently on screen.
        visible = visible_tiles(axes.get_xlim(), axes.get_ylim(), world, axes.bbox.width, axes.bbox.height)
        redraw = False

        # Read the download result only after it finishes so the window stays responsive.
        if pending is not None and pending.done():
            try:
                images = pending.result()
            except OSError:
                attribution.set_text("Map tiles unavailable  ·  © OpenStreetMap contributors")
            else:
                # The view may have changed during the download. Draw only tiles that are still needed.
                for (level, x, y), image in images.items():
                    if (level, x, y) in visible:
                        # Convert the tile's column and row into its position on the map.
                        size = 2 * world / 2 ** level
                        left, top = x * size - world, world - y * size
                        artists[level, x, y] = axes.imshow(
                            image, extent=(left, left + size, top - size, top),
                            origin="upper", interpolation="bilinear", aspect="auto", zorder=2.5,
                        )
                attribution.set_text("© OpenStreetMap contributors")

            # Clear the finished job so a later request can start.
            pending = None
            redraw = True

        # Remove old tiles only once all tiles for the current view are on screen.
        if pending is None and set(visible).issubset(artists):
            for tile in artists.keys() - set(visible):
                artists.pop(tile).remove()

        # If the tile list changed and no job is running, download only the tiles we haven't drawn.
        if pending is None and visible != requested:
            missing = tuple(tile for tile in visible if tile not in artists)
            attribution.set_visible(bool(visible))
            attribution.set_text("Loading map…  ·  © OpenStreetMap contributors" if missing
                                 else "© OpenStreetMap contributors")
            if missing:
                pending = executor.submit(load_tiles, missing)
            # Remember this list so the next timer tick doesn't request it again.
            requested = visible
            redraw = True

        # Redraw once for any tile or status changes made on this tick.
        if redraw:
            figure.canvas.draw_idle()

    timer = figure.canvas.new_timer(interval=250)
    timer.add_callback(update_tiles)
    timer.start()

    return timer, executor


def load_eea_stations(data_dir):
    """
    Loads the EEA stations to be displayed on the map
    """

    # Leave the station overlay unavailable until the index has been generated.
    index_fn = data_dir / "eea" / "index.json"
    if not index_fn.is_file():
        return {}

    # Group station coordinates by type using the station-level metadata.
    with index_fn.open(encoding="utf-8") as source:
        index = json.load(source)
    stations_by_type = defaultdict(list)

    for station in index["stations"].values():
        station_type = station["Air Quality Station Type"] or ""
        stations_by_type[station_type].append((station["Longitude"], station["Latitude"]))

    return stations_by_type


def add_station_overlay(figure, axes, geographic, data_dir):
    """
    Add a checkbox and legend for the stations in the EEA index.
    Draws the EEA stations, when the user activates the checkbox.
    """

    # Add an optional station layer and legend when the station index contains stations.
    stations_by_type = load_eea_stations(data_dir)
    if not stations_by_type:
        return None

    styles = {"background": ("o", "#24734c"), "traffic": ("^", "#b44129"), "industrial": ("s", "#603e90")}
    station_layers = []
    for station_type, coordinates in sorted(stations_by_type.items()):
        longitude, latitude = zip(*coordinates)
        marker, color = styles.get(station_type, ("D", "#4b5563"))
        station_layers.append(axes.scatter(
            longitude, latitude, transform=geographic,
            marker=marker, color=color, edgecolors="white", linewidths=0.5,
            s=30, zorder=4, label=station_type.capitalize() or "Unknown",
        ))

    # Checkbox
    toggle = CheckButtons(add_control_panel(figure, 1.68, 0.34), ["EEA stations"])

    # Legend
    legend = axes.legend(handles=station_layers, loc="upper right")
    legend.set_zorder(10)
    legend.set_visible(False)
    for layer in station_layers:
        layer.set_visible(False)

    # Make checkbox set station scatter plot visible / invisible
    def toggle_stations(_label):
        visible, = toggle.get_status()
        for layer in station_layers:
            layer.set_visible(visible)
        legend.set_visible(visible)
        figure.canvas.draw_idle()

    toggle.on_clicked(toggle_stations)
    return toggle


def add_control_panel(figure, top, height, width=1.35):
    """
    Create and return a Matplotlib axes for controls overlaid on the map.
    This is where the surrounding box for the "BBox" and "Polygon" radio buttons
    as well as the instructions are placed by 'add_drawing_controls' below.

    The top offset, height, and width are in inches so the panel keeps its
    size and its distance from the upper-left corner when the window resizes.
    """

    # Matplotlib calls this locator at draw time with the current figure size.
    def locate(_axes, _renderer):
        # Convert inches to fractions of the figure. Matplotlib measures y from the bottom,
        # so subtract both the top offset and the panel height to find its lower edge.
        width_in, height_in = figure.get_size_inches()
        return Bbox.from_bounds(0.10 / width_in, 1 - (top + height) / height_in,
                                width / width_in, height / height_in)

    # Draw the panel above the map. The locator replaces the initial axes bounds.
    panel = figure.add_axes((0, 0, 1, 1), axes_locator=locate, zorder=20, facecolor="#ffffff")

    # Keep Matplotlib's built-in pan and zoom from changing the panel's view.
    panel.set_navigate(False)
    return panel


def add_drawing_controls(figure, axes, projection, geographic, show_result):
    """
    Add the drawing tools and format completed shapes for copying.
    """

    def show_bounds(start, end):
        # Normalize the bounds so dragging in any direction produces the same output.
        lon1, lat1 = geographic.transform_point(start.xdata, start.ydata, projection)
        lon2, lat2 = geographic.transform_point(end.xdata, end.ydata, projection)
        west, east = sorted((lon1, lon2))
        south, north = sorted((lat1, lat2))
        show_result(f"bbox = ({west:.6f}, {south:.6f}, {east:.6f}, {north:.6f})")

    def show_polygon(vertices):
        # Convert the map points to longitude and latitude.
        ring = [geographic.transform_point(x, y, projection) for x, y in vertices]

        # Follow the config's counterclockwise order and keep the first clicked vertex first.
        if not LinearRing(ring).is_ccw:
            ring = [ring[0], *reversed(ring[1:])]

        # Repeat the first vertex to close the ring in the TOML output.
        lines = [f"    [{lon:.6f}, {lat:.6f}]," for lon, lat in (*ring, ring[0])]
        show_result("\n".join(["spatial_polygon = [", *lines, "]"]))

    # Create both drawing tools and let the radio buttons choose which one handles clicks.
    bbox = RectangleSelector(
        axes, show_bounds, button=[MouseButton.LEFT], useblit=True, minspanx=3, minspany=3, spancoords="pixels",
        props={"facecolor": "#2888c94d", "edgecolor": "#144f78", "linewidth": 1.5, "alpha": None, "zorder": 5},
    )

    polygon = LeftClickPolygonSelector(
        axes, show_polygon, useblit=True,
        props={"color": "#144f78", "linewidth": 2, "zorder": 5},
        handle_props={"markerfacecolor": "#2888c9", "markeredgecolor": "#144f78", "zorder": 6},
    )

    modes = RadioButtons(add_control_panel(figure, 0.10, 0.60), ("BBox", "Polygon"))
    
    # Help panel
    help_panel = add_control_panel(figure, 0.72, 0.94, width=2.35)
    help_panel.set_xticks([])
    help_panel.set_yticks([])
    instructions = help_panel.text(0.05, 0.90, "", va="top", fontsize=9, linespacing=1.4)

    def set_mode(mode):
        # Keep only the selected drawing tool active.
        is_bbox = mode == "BBox"
        bbox.set_active(is_bbox)
        bbox.set_visible(is_bbox)
        polygon.set_active(not is_bbox)
        polygon.set_visible(not is_bbox)
        drawing = ("Left-drag to draw a bounding box." if is_bbox else
                   "Left-click to add vertices.\nClick the first vertex to close.")
        instructions.set_text(f"{drawing}\nEsc clears the selection.\nRight-drag to pan. Scroll to zoom.")
        figure.canvas.draw_idle()

    modes.on_clicked(set_mode)
    set_mode("BBox")

    return bbox, polygon, modes


def main():
    """
    Show a global, zoomable map with OSM overlay.

    Displays the coordinates of completed bounding boxes or polygons in a copyable text field at the bottom.
    Optionally displays location of in situ monitoring stations from the `index.json` file produced `index_eea.py`.
    """

    # Load the project configuration and resolve the shared data directory.
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=Path, default=SCRIPT_DIR / "config.toml", help="Path to the TOML configuration file (default: config.toml beside this script)")
    args = parser.parse_args()
    cfg = read_config(args.config)
    data_dir = Path(cfg.get("data_dir") or SCRIPT_DIR / "data")

    # Reserve space below the map for a native text field with selection and clipboard support.
    window = tk.Tk()
    window.title("Map bounds")
    window.protocol("WM_DELETE_WINDOW", window.quit)
    results = ScrolledText(window, height=5, width=1, wrap="none", font="TkFixedFont", state="disabled", takefocus=True)
    results.pack(side="bottom", fill="x", padx=8, pady=8)

    def show_result(text):
        # Replace the previous result while keeping the field read-only between selections.
        results.configure(state="normal")
        results.delete("1.0", "end")
        results.insert("1.0", text)
        results.configure(state="disabled")

    # Embed the global map in the same window as the results.
    projection = ccrs.Mercator.GOOGLE
    geographic = ccrs.PlateCarree()
    world = projection.x_limits[1]

    figure = Figure(figsize=(11, 11))
    canvas = FigureCanvasTkAgg(figure, master=window)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    axes = figure.add_axes((0, 0, 1, 1), projection=projection)
    axes.set_global()
    axes.set_autoscale_on(False)
    axes.set_facecolor("#e2f0f8")
    axes.stock_img()
    axes.set_aspect("auto")
    axes.gridlines(color="#81939d", linewidth=0.4, alpha=0.55)

    # Add zooming functionality
    def zoom(event):
        # Anchor the zoom to the pointer and keep the view inside the world extent.
        if event.inaxes is not axes:
            return

        factor = 1.25 ** -event.step
        for anchor, limits, set_limits, extent in (
            (event.xdata, axes.get_xlim(), axes.set_xlim, world),
            (event.ydata, axes.get_ylim(), axes.set_ylim, world),
        ):
            low, high = limits
            span = min((high - low) * factor, 2 * extent)
            new_low = max(-extent, min(anchor + (low - anchor) * factor, extent - span))
            set_limits(new_low, new_low + span)

        figure.canvas.draw_idle()

    # Pan with the right button without activating a mode that locks rectangle selection.
    panning = False

    def start_pan(event):
        nonlocal panning
        if event.inaxes is axes and event.button == MouseButton.RIGHT and axes.get_navigate_mode() is None:
            axes.start_pan(event.x, event.y, MouseButton.LEFT)
            panning = True

    def drag_pan(event):
        if panning:
            axes.drag_pan(MouseButton.LEFT, event.key, event.x, event.y)
            figure.canvas.draw_idle()

    def end_pan(event):
        nonlocal panning
        if panning and event.button == MouseButton.RIGHT:
            axes.end_pan()
            panning = False

    # Keep widget references alive until the window closes.
    drawing_controls = add_drawing_controls(figure, axes, projection, geographic, show_result)
    station_checkbox = add_station_overlay(figure, axes, geographic, data_dir)

    # Start loading tiles and register the map navigation callbacks.
    timer, executor = start_tile_updates(figure, axes, world, lambda: panning)
    figure.canvas.mpl_connect("button_press_event", start_pan)
    figure.canvas.mpl_connect("motion_notify_event", drag_pan)
    figure.canvas.mpl_connect("button_release_event", end_pan)
    figure.canvas.mpl_connect("scroll_event", zoom)
    try:
        canvas.draw()
        window.mainloop()
    finally:
        timer.stop()
        executor.shutdown(wait=False, cancel_futures=True)
        window.destroy()


if __name__ == "__main__":
    main()
