"""A drawn rupture as a Standard Rupture Format file, written and read back.

Version 2.0, which records each point's shear speed and density. The SRF is in CGS.
Slip is in centimetres and area in square centimetres. Slip rate and shear speed are
in centimetres per second, and density is in grams per cubic centimetre. This module is the only
place those units appear. Depth stays in kilometres and positions are WGS84 longitude
and latitude.

Every plane of every segment is one SRF plane, in the order :func:`generate` drew the
segments. Its points run down dip in rows, with the along-strike index varying first,
as the format orders them. A plane with cells off the fault, as a curved surface's
chart has, writes only its occupied cells, in that order, as one row: ``ndip`` is 1
and ``nstk`` counts them. The simulation codes read the points alone, so the header
need not hold a grid.

Each point's strike is its cell's own, which
:func:`~rupture_generator.geometry.crs.cell_lon_lat_strike` turns from
:attr:`Geometry.strike` into a true azimuth. Rake, measured from strike, means the same
however the chart's grid lies, and no strike includes the projection's grid
convergence.
"""

import dataclasses
import itertools
import secrets
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyproj
import srf

from rupture_generator._kernels import synthesise_pulses
from rupture_generator.errors import RuptureGeneratorError
from rupture_generator.geometry import CellArray, CellMask, Geometry, NodeArray
from rupture_generator.geometry.crs import cell_lon_lat_strike, to_lon_lat
from rupture_generator.geometry.geometry import bordering
from rupture_generator.rupture.generator import SegmentRupture
from rupture_generator.rupture.medium import rigidity_pa
from rupture_generator.rupture.realisation import Hypocentre, Realisation

CM_PER_M = 100.0
CM_PER_KM = 1.0e5
CM2_PER_KM2 = 1.0e10

NO_HYPOCENTRE = -999.0
"""``shyp`` and ``dhyp`` on a plane the rupture did not start on."""


class Pulses(NamedTuple):
    """A segment's slip-rate pulses, stored rather than synthesised.

    Cell ``(i, j)`` slips at ``slip_rate_m_s[offset[i, j] : offset[i, j] +
    samples[i, j]]``, one sample every ``dt_s`` from its onset. The rows run end to
    end in C order over the chart's cells, so ``offset`` is the exclusive cumulative
    sum of ``samples``. A cell with no samples does not slip.

    Attributes
    ----------
    offset : np.ndarray
        Where each cell's pulse starts in ``slip_rate_m_s``, ``(dip, strike)``.
    samples : np.ndarray
        How many samples each cell's pulse has, ``(dip, strike)``.
    slip_rate_m_s : np.ndarray
        Every pulse end to end, in metres per second, in single precision.
    """

    offset: np.ndarray
    samples: np.ndarray
    slip_rate_m_s: np.ndarray


def synthesise(
    name: str,
    slip_m: np.ndarray,
    rise_time_s: np.ndarray,
    dt_s: float,
    beta: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subfaults' slip-rate pulses, in the single precision an SRF holds.

    Parameters
    ----------
    name : str
        The segment, for an error message.
    slip_m, rise_time_s : np.ndarray
        Each subfault's slip in metres and rise time in seconds, one dimensional.
    dt_s : float
        The sample interval in seconds.
    beta : np.ndarray or None
        Each subfault's pulse shape, or ``None`` for impulses.

    Returns
    -------
    row_offsets : np.ndarray
        Subfault ``k``'s pulse is ``slip_rate_m_s[row_offsets[k] : row_offsets[k +
        1]]``, empty where its slip is too small to resolve.
    slip_rate_m_s : np.ndarray
        Every pulse end to end, in metres per second, ``float32``.

    Raises
    ------
    RuptureGeneratorError
        For a slipping subfault whose rise time rounds to no samples at ``dt_s``, or
        a ``beta`` outside ``(0, 0.5]``.
    """
    try:
        row_offsets, rates = synthesise_pulses(
            np.ascontiguousarray(slip_m),
            np.ascontiguousarray(rise_time_s),
            dt_s,
            None if beta is None else np.ascontiguousarray(beta),
        )
    except ValueError as error:
        raise RuptureGeneratorError(f"{name}: {error}") from error
    return row_offsets, rates.astype(np.float32)


def _check_pulses(name: str, pulses: Pulses, geometry: Geometry) -> None:
    """Refuse stored pulses that do not fit the chart or each other."""
    samples = np.asarray(pulses.samples)
    if (
        np.shape(pulses.offset) != geometry.cells
        or samples.shape != geometry.cells
        or np.ndim(pulses.slip_rate_m_s) != 1
    ):
        raise RuptureGeneratorError(
            f"{name}: stored pulses are not shaped as its {geometry.cells} cells"
        )
    if np.any(samples < 0) or int(samples.sum()) != np.size(pulses.slip_rate_m_s):
        raise RuptureGeneratorError(
            f"{name}: stored pulses count {int(samples.sum())} samples, and their "
            f"slip rate holds {np.size(pulses.slip_rate_m_s)}"
        )
    exclusive = np.cumsum(samples) - samples.ravel()
    if not np.array_equal(np.ravel(pulses.offset), exclusive):
        raise RuptureGeneratorError(
            f"{name}: stored pulse offsets do not run end to end in C order"
        )


def _plane_slices(geometry: Geometry) -> list[slice]:
    """Each plane's cell columns, in trace order."""
    edges = np.cumsum([0, *geometry.plane_cells])
    return [slice(int(a), int(b)) for a, b in itertools.pairwise(edges)]


def _top_centre_km(nodes: NodeArray, occupied: CellMask) -> np.ndarray:
    """The point halfway along the top outline of a plane's occupied cells, in plan.

    The outline runs along the top edge of each column's shallowest occupied cell, in
    column order, joined from one column to the next.
    """
    columns = np.flatnonzero(occupied.any(axis=0))
    rows = occupied[:, columns].argmax(axis=0)
    corners = np.stack([nodes[rows, columns], nodes[rows, columns + 1]], axis=1)
    outline = corners.reshape(-1, 3)[:, :2]
    steps_km = np.linalg.norm(np.diff(outline, axis=0), axis=-1)
    arc_km = np.concatenate([[0.0], np.cumsum(steps_km)])
    half_km = 0.5 * arc_km[-1]
    k = min(int(np.searchsorted(arc_km, half_km, side="right")) - 1, len(steps_km) - 1)
    fraction = (half_km - arc_km[k]) / steps_km[k] if steps_km[k] > 0 else 0.0
    return outline[k] + fraction * (outline[k + 1] - outline[k])


def _planes(
    name: str,
    geometry: Geometry,
    strike_deg: CellArray,
    hypocentre: Hypocentre | None,
    transformer: pyproj.Transformer,
) -> list[srf.Plane]:
    """One header per plane, summarising the plane's occupied cells.

    A header's ``dtop`` is the shallowest depth of an occupied cell's node, and its
    centre lies halfway along the occupied cells' top outline. Its ``dip`` is their
    mean dip and its ``stk`` their circular mean strike. ``nstk`` and
    ``ndip`` count every cell, as the points do, and ``len`` and ``wid`` are the
    chart's own extents along its top row and first column, so ``len / nstk`` and
    ``wid / ndip`` are the steps between points. In an SRF the points record the
    geometry and the plane headers only summarise it, so a header need not describe a
    rectangle.

    A plane with cells off the fault is one row of its occupied cells instead.
    ``len / nstk`` and ``wid`` are then their mean steps along strike and down dip,
    and ``shyp`` names the hypocentre's cell, at its centre, with ``dhyp`` half of
    ``wid``.

    ``hypocentre`` is the realisation's if it lies on this segment. The plane holding
    it gets a ``shyp`` and ``dhyp`` in the chart's coordinates, along the top row from
    the plane's middle and down the first column, and every other plane gets neither.
    A reader places them in steps of ``len / nstk`` and ``wid / ndip``, so each is
    the hypocentre's fractional cell index times that step. Off the fault a curved
    chart's top row and first column step unevenly, and the distances along them
    would name another cell.

    Raises
    ------
    RuptureGeneratorError
        For a plane with no occupied cell, which has no fault to summarise.
    """
    arc_km = geometry.strike_arc_km
    width_km = float(geometry.dip_arc_km[-1])
    if hypocentre is not None:
        strike_cells = float(
            np.interp(hypocentre.strike_km, arc_km, np.arange(arc_km.size))
        )
        dip_cells = float(
            np.interp(
                hypocentre.dip_km, geometry.dip_arc_km, np.arange(geometry.cells[0] + 1)
            )
        )
    headers = []
    for number, (columns, plane) in enumerate(
        zip(_plane_slices(geometry), geometry.plane_nodes(), strict=True)
    ):
        occupied = geometry.occupied[:, columns]
        if not occupied.any():
            raise RuptureGeneratorError(
                f"{name}: plane {number} has no occupied cell, so no fault for an SRF "
                "plane header to summarise"
            )
        start_km, end_km = float(arc_km[columns.start]), float(arc_km[columns.stop])
        centre_lon, centre_lat = to_lon_lat(
            transformer, *_top_centre_km(plane, occupied)
        )
        azimuth_rad = np.radians(strike_deg[:, columns][occupied])
        mean_strike_deg = np.degrees(
            np.arctan2(np.sin(azimuth_rad).sum(), np.cos(azimuth_rad).sum())
        )
        on_plane = hypocentre is not None and start_km <= hypocentre.strike_km <= end_km
        if occupied.all():
            nstk, ndip = columns.stop - columns.start, geometry.cells[0]
            length_km, wid_km = end_km - start_km, width_km
            shyp, dhyp = (
                (
                    ((strike_cells - columns.start) / nstk - 0.5) * length_km,
                    dip_cells / ndip * wid_km,
                )
                if on_plane
                else (NO_HYPOCENTRE, NO_HYPOCENTRE)
            )
        else:
            nstk, ndip = int(occupied.sum()), 1
            along = np.linalg.norm(np.diff(plane, axis=1), axis=-1)
            down = np.linalg.norm(np.diff(plane, axis=0), axis=-1)
            length_km = nstk * float((0.5 * (along[:-1] + along[1:]))[occupied].mean())
            wid_km = float((0.5 * (down[:, :-1] + down[:, 1:]))[occupied].mean())
            shyp, dhyp = NO_HYPOCENTRE, NO_HYPOCENTRE
            if on_plane and hypocentre is not None:
                i, j = geometry.cell_at(hypocentre.strike_km, hypocentre.dip_km)
                k = int(occupied[:i].sum() + occupied[i, : j - columns.start].sum())
                shyp, dhyp = ((k + 0.5) / nstk - 0.5) * length_km, 0.5 * wid_km
        headers.append(
            srf.Plane(
                elon=float(centre_lon),
                elat=float(centre_lat),
                nstk=nstk,
                ndip=ndip,
                len=length_km,
                wid=wid_km,
                stk=float(mean_strike_deg % 360.0),
                dip=float(geometry.dip_deg[:, columns][occupied].mean()),
                dtop=float(plane[..., 2][bordering(occupied, (0, 1))].min()),
                shyp=shyp,
                dhyp=dhyp,
            )
        )
        if on_plane:
            hypocentre = None
    return headers


def _plane_points(
    name: str,
    rupture: SegmentRupture,
    columns: slice,
    lon_deg: CellArray,
    lat_deg: CellArray,
    strike_deg: CellArray,
    pulses: Pulses | None,
) -> tuple[srf.Points, srf.SlipRate]:
    """One plane's points and slip-rate rows, in SRF order and SRF units.

    Only the plane's occupied cells, which is all of them on a plane without holes.
    The rows are ``pulses``' where given, and synthesised otherwise.

    Raises
    ------
    RuptureGeneratorError
        For a slipping subfault whose rise time rounds to no samples at the segment's
        ``dt_s``, or a ``beta`` outside ``(0, 0.5]``.
    """
    geometry, dt_s, beta = rupture.geometry, rupture.dt_s, rupture.beta

    occupied = geometry.occupied[:, columns]

    def cells(field: CellArray) -> np.ndarray:
        return np.ascontiguousarray(field[:, columns][occupied])

    lon, lat = cells(lon_deg), cells(lat_deg)
    slip_m = cells(rupture.slip_m)
    if pulses is None:
        row_offsets, rates = synthesise(
            name,
            slip_m,
            cells(rupture.rise_time_s),
            dt_s,
            None if beta is None else cells(beta),
        )
    else:
        starts = pulses.offset[:, columns][occupied]
        counts = pulses.samples[:, columns][occupied]
        row_offsets = np.concatenate([[0], np.cumsum(counts)])
        # Each sample's index in the stored rows: its row's start, plus how far
        # into its row it lies.
        within = np.arange(row_offsets[-1]) - np.repeat(row_offsets[:-1], counts)
        rates = np.asarray(pulses.slip_rate_m_s, dtype=np.float32)[
            np.repeat(starts, counts) + within
        ]

    def single(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32)

    # The kernel leaves the pulse empty where slip is too small to resolve. The file
    # records a point with an empty pulse as not slipping.
    slip_m = np.where(np.diff(row_offsets) > 0, slip_m, 0.0)

    points = srf.Points(
        lon=single(lon),
        lat=single(lat),
        dep=single(cells(geometry.centres[..., 2])),
        stk=single(cells(strike_deg)),
        dip=single(cells(geometry.dip_deg)),
        area=single(cells(geometry.areas_km2) * CM2_PER_KM2),
        tinit=single(cells(rupture.onset_s)),
        dt=np.full(lon.size, dt_s, dtype=np.float32),
        rake=single(cells(rupture.rake_deg)),
        slip1=single(slip_m * CM_PER_M),
        vs=single(cells(rupture.shear_speed_km_s) * CM_PER_KM),
        density=single(cells(rupture.density_g_cm3)),
    )
    slip_rate = srf.SlipRate(
        offsets=row_offsets.astype(np.uintp), values=rates * np.float32(CM_PER_M)
    )
    return points, slip_rate


Geography = Mapping[str, tuple[CellArray, CellArray, CellArray]]
"""Each segment's cell longitudes, latitudes and true strikes, in degrees, by name."""


def _srf_parts(
    realisation: Realisation[SegmentRupture],
    transformer: pyproj.Transformer,
    pulses: Mapping[str, Pulses] | None,
    geography: Geography | None,
) -> tuple[list[srf.Plane], Iterator[tuple[srf.Points, srf.SlipRate]]]:
    """The plane headers of a realisation's SRF, and its planes' points in file order.

    A segment missing from ``geography`` has its positions and strikes worked out
    from its chart, and one missing from ``pulses`` has its pulses synthesised.

    Raises
    ------
    RuptureGeneratorError
        For stored pulses that do not fit their segment's cells or run end to end, or
        a plane with no occupied cell. Synthesising the points, as they are iterated,
        raises it for a pulse the kernel refuses.
    """
    pulses = pulses or {}
    for name, stored in pulses.items():
        if name in realisation:
            _check_pulses(name, stored, realisation[name].geometry)
    hypocentre = realisation.hypocentre
    planes: list[srf.Plane] = []
    places: dict[str, tuple[CellArray, CellArray, CellArray]] = dict(geography or {})
    for name, rupture in realisation.items():
        if name not in places:
            places[name] = cell_lon_lat_strike(transformer, rupture.geometry)
        on_segment = hypocentre if hypocentre and hypocentre.segment == name else None
        planes.extend(
            _planes(name, rupture.geometry, places[name][2], on_segment, transformer)
        )

    def points() -> Iterator[tuple[srf.Points, srf.SlipRate]]:
        for name, rupture in realisation.items():
            for columns in _plane_slices(rupture.geometry):
                yield _plane_points(
                    name, rupture, columns, *places[name], pulses.get(name)
                )

    return planes, points()


def write_rupture(
    path: str | Path,
    realisation: Realisation[SegmentRupture],
    *,
    comments: Sequence[str] = (),
    pulses: Mapping[str, Pulses] | None = None,
) -> None:
    """Write drawn segments, and the rock each one read, as an SRF.

    Each segment's slip rates are its stored ``pulses`` where given, and are
    synthesised from its slip, rise time and pulse shape otherwise. Either way they
    are single precision in metres per second before the conversion to the file's
    units, so stored pulses that were synthesised write the same bytes.

    The file goes to a hidden sibling of ``path`` first and replaces ``path`` only once
    it's whole. A failed write leaves ``path`` as it was.

    Parameters
    ----------
    path : str or Path
        Where to write the file.
    realisation : Realisation of SegmentRupture
        The drawn fault system, written in its segments' order. Its projection and
        hypocentre locate the planes, and each segment's pulse sets its slip rates.
    comments : sequence of str, optional
        The header's comment lines, such as the run's record, one line each.
    pulses : Mapping of str to Pulses, optional
        Stored slip-rate pulses, by segment name. A segment missing from it has its
        pulses synthesised.

    Raises
    ------
    RuptureGeneratorError
        For a ``beta`` outside ``(0, 0.5]``, a slipping subfault's negative or
        non-finite rise time, a plane with no occupied cell to summarise in its
        header, stored pulses that do not fit their segment's cells or run end to
        end, or points or comments the SRF writer refuses. A rise
        time under half of ``dt_s`` is no error: that subfault slips within one
        sample.
    OSError
        If writing the file fails.
    """
    path = Path(path)
    transformer = pyproj.Transformer.from_crs(
        realisation.crs, "EPSG:4326", always_xy=True
    )
    planes, points = _srf_parts(realisation, transformer, pulses, None)
    partial = path.with_name(f".{path.name}.{secrets.token_hex(4)}.partial")
    try:
        with srf.Writer(partial, planes, comments=comments) as writer:
            for plane_points, slip_rate in points:
                writer.write(plane_points, slip_rate)
        partial.replace(path)
    except srf.SrfError as error:
        raise RuptureGeneratorError(f"{path}: {error}") from error
    finally:
        partial.unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True, eq=False)
class RupturePoints:
    """A rupture's points in SI, one array per point column, in SRF order.

    :func:`read_rupture` reads one from an SRF, and :func:`rupture_points` makes one
    from a drawn realisation, with the points and headers its SRF would hold.

    Parameters
    ----------
    planes : tuple of srf.Plane
        The plane headers, as the file states them.
    hypocentre : tuple of float or None
        ``(longitude, latitude, depth_km)``, or ``None`` if no plane records one.
    lon_deg, lat_deg : np.ndarray
        Each point's WGS84 longitude and latitude in degrees.
    depth_km : np.ndarray
        Each point's depth in kilometres.
    strike_deg, dip_deg : np.ndarray
        Each point's strike and dip in degrees.
    area_m2 : np.ndarray
        Each point's area in square metres.
    onset_s : np.ndarray
        When each point starts to slip, in seconds.
    dt_s : np.ndarray
        Each point's slip-rate sample interval in seconds.
    rake_deg : np.ndarray
        Each point's rake in degrees.
    slip_m : np.ndarray
        Each point's slip, in metres.
    pulse_duration_s : np.ndarray
        How long each point's slip-rate pulse runs in the file, in seconds, which is
        its sample count times its ``dt``. Since an SRF has no rise time column, this
        is the nearest thing to one it holds, and a poor one: a single-sample impulse
        spans a few samples whatever the generator drew for its rise time.
    shear_speed_km_s : np.ndarray
        The shear speed at each point in kilometres per second.
    density_g_cm3 : np.ndarray
        The density at each point in grams per cubic centimetre.
    pulse_offsets : np.ndarray
        Row offsets into ``pulses_m_s``: point ``k``'s slip rate is
        ``pulses_m_s[pulse_offsets[k]:pulse_offsets[k + 1]]``, from its own onset.
    pulses_m_s : np.ndarray
        Every point's slip rate in metres per second, end to end, in single precision
        as the file holds it.
    rise_time_s : np.ndarray or None
        Each point's rise time in seconds, where the source records one. An SRF
        does not, so it is ``None`` for a rupture read from one.
    """

    planes: tuple[srf.Plane, ...]
    hypocentre: tuple[float, float, float] | None
    lon_deg: np.ndarray
    lat_deg: np.ndarray
    depth_km: np.ndarray
    strike_deg: np.ndarray
    dip_deg: np.ndarray
    area_m2: np.ndarray
    onset_s: np.ndarray
    dt_s: np.ndarray
    rake_deg: np.ndarray
    slip_m: np.ndarray
    pulse_duration_s: np.ndarray
    shear_speed_km_s: np.ndarray
    density_g_cm3: np.ndarray
    pulse_offsets: np.ndarray
    pulses_m_s: np.ndarray
    rise_time_s: np.ndarray | None = None

    @property
    def rigidity_pa(self) -> np.ndarray:
        """np.ndarray: Each point's rigidity in pascals, from the file's own rock."""
        return rigidity_pa(self.shear_speed_km_s, self.density_g_cm3)


def _along(index: float, count: int) -> tuple[int, float]:
    """The point a fractional index starts from, and how far past it, extrapolating."""
    if count == 1:
        return 0, 0.0
    start = min(max(int(np.floor(index)), 0), count - 2)
    return start, index - start


def _hypocentre(plane: srf.Plane, positions: np.ndarray) -> tuple[float, float, float]:
    """The inverse of :func:`_planes`, read off the plane's own points.

    ``shyp`` and ``dhyp`` are fractions of ``len`` and ``wid`` along the plane's own
    edges, and the points are its cell centres, so the hypocentre is a bilinear
    reading of them. Within half a cell of an edge the reading extrapolates, which is
    exact on a flat plane.

    Parameters
    ----------
    plane : srf.Plane
        The header holding the hypocentre.
    positions : np.ndarray
        That plane's points, ``(ndip, nstk, 3)``: longitude, latitude and depth.
    """
    j, u = _along((plane.shyp / plane.len + 0.5) * plane.nstk - 0.5, plane.nstk)
    i, v = _along(plane.dhyp / plane.wid * plane.ndip - 0.5, plane.ndip)
    right, below = min(j + 1, plane.nstk - 1), min(i + 1, plane.ndip - 1)
    top = (1.0 - u) * positions[i, j] + u * positions[i, right]
    bottom = (1.0 - u) * positions[below, j] + u * positions[below, right]
    lon, lat, depth = (1.0 - v) * top + v * bottom
    return float(lon), float(lat), float(depth)


def read_rupture(path: str | Path) -> RupturePoints:
    """Read a version 2 SRF, as :func:`write_rupture` writes, into SI.

    Only the ``slip1`` component comes back, the only one this package writes. A
    regular file is memory-mapped. This function reads anything else, such as a pipe,
    whole.

    Parameters
    ----------
    path : str or Path
        The SRF to read.

    Returns
    -------
    RupturePoints
        The file's points and pulses, in SI.

    Raises
    ------
    RuptureGeneratorError
        If the file isn't an SRF, or is version 1 and so lacks the rock.
    OSError
        If reading the file fails.
    """
    path = Path(path)
    try:
        # srf.read memory-maps a path, and refuses a pipe or a terminal as empty.
        parsed = srf.read(path if path.is_file() else path.read_bytes())
    except srf.SrfError as error:
        message = str(error)
        if not message.startswith(f"{path}:"):
            message = f"{path}: {message}"
        raise RuptureGeneratorError(message) from error
    if parsed.points.vs is None or parsed.points.density is None:
        raise RuptureGeneratorError(
            f"{path} is a version 1 SRF, which records no shear speed or density"
        )
    return _from_srf(parsed)


def _from_srf(parsed: srf.Srf) -> RupturePoints:
    """A version 2 SRF's planes, points and pulses in SI."""
    points = parsed.points
    assert points.vs is not None and points.density is not None
    pulses = parsed.slip_rate.values / np.float32(CM_PER_M)
    positions = np.column_stack([points.lon, points.lat, points.dep]).astype(np.float64)
    hypocentre = None
    for plane, run in zip(parsed.planes, parsed.plane_points, strict=True):
        if plane.shyp != NO_HYPOCENTRE:
            grid = positions[run].reshape(plane.ndip, plane.nstk, 3)
            hypocentre = _hypocentre(plane, grid)
            break
    return RupturePoints(
        planes=tuple(parsed.planes),
        hypocentre=hypocentre,
        lon_deg=points.lon.astype(np.float64),
        lat_deg=points.lat.astype(np.float64),
        depth_km=points.dep.astype(np.float64),
        strike_deg=points.stk.astype(np.float64),
        dip_deg=points.dip.astype(np.float64),
        area_m2=points.area.astype(np.float64) / CM_PER_M**2,
        onset_s=points.tinit.astype(np.float64),
        dt_s=points.dt.astype(np.float64),
        rake_deg=points.rake.astype(np.float64),
        slip_m=points.slip1.astype(np.float64) / CM_PER_M,
        pulse_duration_s=parsed.rise,
        shear_speed_km_s=points.vs.astype(np.float64) / CM_PER_KM,
        density_g_cm3=points.density.astype(np.float64),
        pulse_offsets=parsed.slip_rate.offsets.astype(np.int64),
        pulses_m_s=pulses,
    )


def _hypocentre_on_chart(
    realisation: Realisation[SegmentRupture], transformer: pyproj.Transformer
) -> tuple[float, float, float] | None:
    """The hypocentre's longitude, latitude and depth in kilometres, on its chart.

    The hypocentre's distances along strike and down dip are fractions of its cell's
    steps along the chart's top row and first column, and the point is that
    fraction of the way across the cell's own four nodes, bilinearly.
    """
    hypocentre = realisation.hypocentre
    if hypocentre is None:
        return None
    geometry = realisation[hypocentre.segment].geometry
    i, j = geometry.cell_at(hypocentre.strike_km, hypocentre.dip_km)
    strike, dip = geometry.strike_arc_km, geometry.dip_arc_km
    u = (hypocentre.strike_km - strike[j]) / (strike[j + 1] - strike[j])
    v = (hypocentre.dip_km - dip[i]) / (dip[i + 1] - dip[i])
    nodes = geometry.nodes[i : i + 2, j : j + 2]
    top = (1.0 - u) * nodes[0, 0] + u * nodes[0, 1]
    bottom = (1.0 - u) * nodes[1, 0] + u * nodes[1, 1]
    east, north, depth_km = (1.0 - v) * top + v * bottom
    lon, lat = to_lon_lat(transformer, east, north)
    return float(lon), float(lat), float(depth_km)


def rupture_points(
    realisation: Realisation[SegmentRupture],
    *,
    pulses: Mapping[str, Pulses] | None = None,
    geography: Geography | None = None,
) -> RupturePoints:
    """A drawn rupture's points as the SRF of it lists them, in SI.

    The plane headers, points and pulses are those :func:`write_rupture` writes,
    read back as :func:`read_rupture` reads them, in the SRF's single precision. Two
    things an SRF cannot hold come from the draw instead: each point's rise time, and
    the hypocentre, placed on its chart rather than read back off its plane's points.

    Parameters
    ----------
    realisation : Realisation of SegmentRupture
        The drawn fault system.
    pulses : Mapping of str to Pulses, optional
        Stored slip-rate pulses, by segment name. A segment missing from it has its
        pulses synthesised.
    geography : Mapping of str to tuple of np.ndarray, optional
        Stored cell longitudes, latitudes and true strikes in degrees, by segment
        name. A segment missing from it has them worked out from its chart.

    Returns
    -------
    RupturePoints
        The points, with ``rise_time_s`` set.

    Raises
    ------
    RuptureGeneratorError
        For stored pulses that do not fit their segment's cells or run end to end, a
        plane with no occupied cell, or a pulse the kernel refuses.
    """
    transformer = pyproj.Transformer.from_crs(
        realisation.crs, "EPSG:4326", always_xy=True
    )
    planes, parts = _srf_parts(realisation, transformer, pulses, geography)
    try:
        points, rates = zip(*parts, strict=True)
        joined = srf.Points(
            **{
                field.name: np.concatenate([getattr(p, field.name) for p in points])
                for field in dataclasses.fields(srf.Points)
            }
        )
        counts = np.concatenate([np.diff(r.offsets.astype(np.int64)) for r in rates])
        slip_rate = srf.SlipRate(
            offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.uintp),
            values=np.concatenate([r.values for r in rates]),
        )
        parsed = srf.Srf(planes, joined, slip_rate)
    except srf.SrfError as error:
        raise RuptureGeneratorError(str(error)) from error
    rise_time_s = [
        rupture.rise_time_s[:, columns][rupture.geometry.occupied[:, columns]]
        for rupture in realisation.values()
        for columns in _plane_slices(rupture.geometry)
    ]
    return dataclasses.replace(
        _from_srf(parsed),
        hypocentre=_hypocentre_on_chart(realisation, transformer),
        rise_time_s=np.concatenate(rise_time_s),
    )


__all__ = [
    "NO_HYPOCENTRE",
    "Pulses",
    "RupturePoints",
    "read_rupture",
    "rupture_points",
    "synthesise",
    "write_rupture",
]
