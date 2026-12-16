"""Draw the README's turntable: slip on a drawn rupture, the camera circling it.

Slip is in :mod:`hero`'s bands, the heavy black lines are the rupture front every
:data:`CONTOUR_S` seconds, and depth is stretched :data:`DEPTH_EXAGGERATION` times so a
shallow-dipping interface shows its shape. ``--surface`` stacks two more views of a curved fault under slip, on the
same camera: the rake measured on its unrolled sheet, with arrows along the hanging
wall's slip, and how far unrolling stretches each triangle of the TSurf file it was
charted from. Only the fault's own cells are drawn: a curved surface's chart leaves the
rest of its rectangle unoccupied. An optional
coastline shapefile, such as Natural Earth's (public domain,
https://www.naturalearthdata.com), is drawn at sea level within
:data:`COAST_MARGIN_KM` of the fault. ``just orbit`` draws ``examples/maule.toml``
and runs this on its fields file, and ``just orbit-ventura`` does
``examples/ventura.toml``::

    uv run --with pyvista --with matplotlib --with imageio --with pyshp \\
        python docs/orbit.py rupture.h5 out.gif [coastline.zip]
"""

import argparse
import gzip
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pyproj
import pyvista as pv
import shapefile
from hero import _slip_bands
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from vtkmodules.vtkRenderingCore import vtkMapper

from rupture_generator import read_fields
from rupture_generator.geometry.surface import (
    MAXIMUM_STRETCH,
    flatten,
    read_tsurf,
    sheet_stretch,
)
from rupture_generator.rupture.generator import SegmentRupture

COAST_MARGIN_KM = 150.0
"""How far past the fault's plan extent the coastline runs."""
COAST_WIDTH_PX = 3.0
"""How heavy the coastline is."""
CONTOUR_S = 10.0
"""The rupture time between contours, in seconds."""
CONTOUR_WIDTH_PX = 4.0
"""How heavy the contours are."""
DEPTH_EXAGGERATION = 3.0
"""How many times depth is stretched against the horizontal."""
ELEVATION_DEG = 45.0
"""How far above the horizon the camera looks down."""
FRAMES = 180
"""How many frames make one turn."""
FPS = 12
"""The turntable's frame rate: a turn takes ``FRAMES / FPS`` seconds."""
WINDOW_PX = (960, 640)
"""The animation's size, with one view."""
STACKED_PX = (960, 1290)
"""The animation's size, with three."""
RAKE_HALF_RANGE_DEG = 45.0
"""How far either side of the mean rake its bands run."""
RAKE_BANDS = 9
"""How many rake bands: odd, so one is centred on the mean."""
ARROWS_ALONG = 22
"""How many slip arrows fit along the longest side of a fault's chart."""
ARROW_FILL = 0.85
"""An arrow's length, as a share of the gap between arrows."""
STRETCH_BANDS = 10
"""How many stretch bands."""


def _bands(colours: list[str], count: int) -> ListedColormap:
    """``count`` flat bands along a ramp through ``colours``."""
    ramp = LinearSegmentedColormap.from_list("ramp", colours)
    return ListedColormap(ramp(np.linspace(0.0, 1.0, count)))


def _slip_arrows(
    ruptures: Iterable[SegmentRupture], centre: np.ndarray, exaggeration: float
) -> pv.PolyData:
    """Arrows of one length along the hanging wall's slip, on a thinned grid of cells,
    in the meshes' centred frame.

    Each is worked out from the strike, dip and rake an SRF records. Depth's stretch
    applies to the arrows too, so they lie in the drawn surface.
    """
    arrows = pv.PolyData()
    for rupture in ruptures:
        geometry = rupture.geometry
        step = -(-max(geometry.cells) // ARROWS_ALONG)
        thinned = np.zeros(geometry.cells, bool)
        thinned[step // 2 :: step, step // 2 :: step] = True
        shown = thinned & geometry.occupied
        east, north = geometry.strike[shown].T
        dip = np.radians(geometry.dip_deg[shown])
        rake = np.radians(rupture.rake_deg[shown])[:, None]
        along = np.stack([east, north, np.zeros_like(east)], -1)
        up_dip = np.stack([-np.cos(dip) * north, np.cos(dip) * east, np.sin(dip)], -1)
        slip = np.cos(rake) * along + np.sin(rake) * up_dip
        stretch = np.array([1.0, 1.0, exaggeration])
        points = pv.PolyData(
            geometry.centres[shown] * np.array([1.0, 1.0, -exaggeration]) - centre
        )
        points["slip"] = slip * stretch
        points["length"] = np.linalg.norm(points["slip"], axis=1)
        arrows += points.glyph(
            orient="slip",
            scale="length",
            factor=ARROW_FILL * step * float(np.mean(geometry.spacing_km)),
            geom=pv.Arrow(
                start=(-0.5, 0.0, 0.0),
                tip_length=0.4,
                tip_radius=0.16,
                shaft_radius=0.05,
            ),
        )
    return arrows


def _stretched(path: str, centre: np.ndarray, exaggeration: float) -> list[pv.PolyData]:
    """Each sheet of a TSurf file with its triangles' stretch in percent, in the
    meshes' centred frame."""
    opened = gzip.open if path.endswith(".gz") else open
    with opened(path, "rt") as handle:
        surfaces = read_tsurf(handle)
    meshes = []
    for vertices, triangles in surfaces.values():
        stretch, _ = sheet_stretch(vertices, triangles, flatten(vertices, triangles))
        points = vertices * np.array([1.0, 1.0, -exaggeration]) - centre
        mesh = pv.PolyData.from_regular_faces(points, triangles)
        mesh.cell_data["stretch"] = 100.0 * stretch
        meshes.append(mesh)
    return meshes


def _draw(
    plotter: pv.Plotter,
    meshes: Sequence[pv.DataSet],
    scalars: str,
    cmap: ListedColormap,
    clim: tuple[float, float],
    title: str,
    above: str | tuple[float, ...] | None = None,
) -> None:
    """Add a fault's meshes to the current view in bands, with their colour bar.

    Values past the last band are drawn in ``above``, or in its colour without one.
    """
    whole = float((clim[1] - clim[0]) / cmap.N).is_integer()
    for number, mesh in enumerate(meshes):
        plotter.add_mesh(
            mesh,
            scalars=scalars,
            cmap=cmap,
            clim=clim,
            above_color=above,
            ambient=0.55,
            diffuse=0.5,
            specular=0.0,
            show_scalar_bar=number == 0,
            scalar_bar_args={
                "title": title,
                "color": "black",
                "vertical": True,
                "position_x": 0.86,
                "position_y": 0.2,
                "width": 0.07,
                "height": 0.6,
                "n_labels": cmap.N + 1,
                "fmt": "%.0f" if whole else "%.1f",
                "above_label": "",
                "title_font_size": 18,
                "label_font_size": 16,
            },
        )


def _faults(
    ruptures: Mapping[str, SegmentRupture], exaggeration: float
) -> tuple[list[pv.UnstructuredGrid], np.ndarray]:
    """Each segment's occupied cells, with slip, rake on the sheet and onset, centred
    and stretched.

    Also the centre taken off, in the projected CRS's kilometres.
    """
    meshes = []
    for rupture in ruptures.values():
        geometry = rupture.geometry
        nodes = geometry.nodes
        grid = pv.StructuredGrid(
            nodes[..., 0], nodes[..., 1], -exaggeration * nodes[..., 2]
        )
        # A structured grid numbers its cells with the first index varying first.
        grid.cell_data["slip"] = rupture.slip_m.ravel(order="F")
        grid.cell_data["rake"] = geometry.rake_on_sheet(rupture.rake_deg).ravel(
            order="F"
        )
        grid.cell_data["onset"] = rupture.onset_s.ravel(order="F")
        meshes.append(
            grid.extract_cells(np.flatnonzero(geometry.occupied.ravel(order="F")))
        )
    points = np.concatenate([mesh.points for mesh in meshes])
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    for mesh in meshes:
        mesh.points -= centre
    return meshes, centre


def _coast(
    path: str,
    crs: pyproj.CRS,
    centre: np.ndarray,
    meshes: list[pv.UnstructuredGrid],
    margin_km: float,
) -> pv.PolyData:
    """The coastline near the fault at sea level, in the meshes' centred frame."""
    points = np.concatenate([mesh.points for mesh in meshes])[:, :2]
    low = points.min(axis=0) - margin_km
    high = points.max(axis=0) + margin_km
    to_crs = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lines = pv.PolyData()
    for shape in shapefile.Reader(path).shapes():
        xy = np.asarray(shape.points, dtype=float)
        if not len(xy):
            continue
        for part in np.split(xy, shape.parts[1:]):
            east, north = to_crs.transform(part[:, 0], part[:, 1])
            plan = np.column_stack([east, north]) / 1000.0 - centre[:2]
            inside = np.all((plan >= low) & (plan <= high), axis=1)
            # Each run of points inside the box is one line.
            breaks = np.flatnonzero(np.diff(inside.astype(int))) + 1
            for run, keep in zip(
                np.split(plan, breaks), np.split(inside, breaks), strict=True
            ):
                if keep[0] and len(run) > 1:
                    line = np.column_stack([run, np.full(len(run), -centre[2])])
                    lines += pv.lines_from_points(line)
    return lines


def main(
    source: str,
    output: str,
    coast: str | None,
    *,
    contour_s: float,
    exaggeration: float,
    elevation_deg: float,
    coast_margin_km: float,
    frames: int,
    surface: str | None,
) -> None:
    """Draw the fields file ``source`` turning, and save the animation as ``output``.

    Parameters
    ----------
    source : str
        A fields file, as ``rupture-generator`` writes for an ``.h5`` output.
    output : str
        Where to save the GIF.
    coast : str, optional
        A coastline shapefile in longitude and latitude, or a zip holding one.
    contour_s : float
        The rupture time between contours, in seconds.
    exaggeration : float
        How many times depth is stretched against the horizontal.
    elevation_deg : float
        How far above the horizon the camera looks down.
    coast_margin_km : float
        How far past the fault's plan extent the coastline runs.
    frames : int
        How many frames make one turn.
    surface : str, optional
        The TSurf file the fault was charted from, to add the rake and stretch views.
    """
    ruptures = read_fields(source)
    meshes, centre = _faults(ruptures, exaggeration)
    slips = np.concatenate([mesh.cell_data["slip"] for mesh in meshes])
    onsets = np.concatenate([mesh.cell_data["onset"] for mesh in meshes])
    levels = np.arange(contour_s, onsets.max(), contour_s)
    cmap, clim = _slip_bands(slips)

    # Lines lying on a face would flicker in and out of it without an offset.
    vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
    views = 1 if surface is None else 3
    plotter = pv.Plotter(
        off_screen=True,
        shape=(views, 1),
        border=False,
        window_size=WINDOW_PX if surface is None else STACKED_PX,
    )
    plotter.set_background("white")
    _draw(plotter, meshes, "slip", cmap, clim, "Slip (m)", tuple(cmap.get_over()))
    for mesh in meshes:
        contours = mesh.cell_data_to_point_data().contour(levels, scalars="onset")
        if contours.n_points:
            plotter.add_mesh(
                contours, color="black", line_width=CONTOUR_WIDTH_PX, lighting=False
            )
    if surface is not None:
        rakes = np.concatenate([mesh.cell_data["rake"] for mesh in meshes])
        mean = 5.0 * round(float(rakes.mean()) / 5.0)
        plotter.subplot(1, 0)
        _draw(
            plotter,
            meshes,
            "rake",
            _bands(["#2166ac", "#f4f4f4", "#b2182b"], RAKE_BANDS),
            (mean - RAKE_HALF_RANGE_DEG, mean + RAKE_HALF_RANGE_DEG),
            "Rake (deg)",
        )
        plotter.add_mesh(
            _slip_arrows(ruptures.values(), centre, exaggeration),
            color="black",
            lighting=False,
        )
        plotter.subplot(2, 0)
        blues = _bands(
            ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"], STRETCH_BANDS
        )
        _draw(
            plotter,
            _stretched(surface, centre, exaggeration),
            "stretch",
            blues,
            (0.0, 100.0 * MAXIMUM_STRETCH),
            "Stretch (%)",
            "black",
        )

    if coast is not None:
        lines = _coast(coast, ruptures.crs, centre, meshes, coast_margin_km)
        for view in range(views):
            plotter.subplot(view, 0)
            plotter.add_mesh(
                lines, color="dimgray", line_width=COAST_WIDTH_PX, lighting=False
            )
    elevation = np.radians(elevation_deg)
    reach = float(
        np.ptp(np.concatenate([mesh.points for mesh in meshes]), axis=0).max()
    )
    plotter.open_gif(output, fps=FPS)
    for azimuth in np.linspace(0.0, 2.0 * np.pi, frames, endpoint=False):
        # From the south first, then round anticlockwise seen from above.
        # The meshes are centred on their bounding box, which the camera circles.
        # Only the direction matters: reset_camera backs off to fit the fault.
        position = (
            10.0
            * reach
            * np.array(
                [
                    np.cos(elevation) * np.sin(azimuth),
                    -np.cos(elevation) * np.cos(azimuth),
                    np.sin(elevation),
                ]
            )
        )
        for view in range(views):
            plotter.subplot(view, 0)
            plotter.camera.up = (0.0, 0.0, 1.0)
            plotter.camera.focal_point = (0.0, 0.0, 0.0)
            plotter.camera.position = tuple(position)
            plotter.reset_camera()
            plotter.camera.zoom(1.15 if views == 1 else 1.3)
        plotter.write_frame()
    plotter.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="fields file to draw")
    parser.add_argument("output", help="GIF to save")
    parser.add_argument("coast", nargs="?", help="coastline shapefile, or its zip")
    parser.add_argument(
        "--contour",
        dest="contour_s",
        type=float,
        default=CONTOUR_S,
        help="seconds between rupture fronts (default: %(default)s)",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=DEPTH_EXAGGERATION,
        help="times depth is stretched (default: %(default)s)",
    )
    parser.add_argument(
        "--elevation",
        dest="elevation_deg",
        type=float,
        default=ELEVATION_DEG,
        help="camera's height above the horizon in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--coast-margin",
        dest="coast_margin_km",
        type=float,
        default=COAST_MARGIN_KM,
        help="kilometres of coastline past the fault (default: %(default)s)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=FRAMES,
        help="frames in one turn (default: %(default)s)",
    )
    parser.add_argument(
        "--surface", help="fault's TSurf file, to add the rake and stretch views"
    )
    main(**vars(parser.parse_args()))
