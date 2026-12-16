"""A drawn rupture as an xarray DataTree in HDF5, and an SRF made from it.

The file is binary and compressed. It keeps every field in double precision and each
subfault's slip-rate pulse in single precision, in metres per second, as an SRF holds
it. The SRF written from the file is byte-identical to the one written from the draw.

The root group's attributes hold ``format_version``, :data:`FORMAT_VERSION` when
written, the projection as WKT in ``crs``, and the hypocentre in
``hypocentre_segment``, ``hypocentre_strike_km`` and ``hypocentre_dip_km``. Its
``segment`` variable names the segments in drawing order, the order the SRF writes
them in, and ``parent`` names the segment that triggered each one, empty for the
hypocentre's.

Each segment is a group of its own name, with its units in each variable's ``units``:

- the drawn cell fields, ``occupied`` and, for a shaped pulse, ``beta``, on
  ``(dip, strike)``;
- the fault's nodes ``nodes_km``, and for a rough fault its smooth chart's
  ``chart_nodes_km``, on ``(node_dip, node_strike, axis)``, its cell
  centres ``centres_km`` on ``(dip, strike, axis)``, and ``plane_cells`` on
  ``plane``;
- for readers outside this package, each cell centre's WGS84 ``lon_deg`` and
  ``lat_deg``, its ``strike_deg`` as a true azimuth, the value an SRF records and
  ``rake_deg`` is measured from, its ``dip_deg`` and its ``area_km2``, on
  ``(dip, strike)``;
- the pulses: ``slip_rate_m_s`` on ``sample``, every occupied cell's slip rate end to
  end in C order over ``(dip, strike)``, with ``pulse_offset`` and ``pulse_samples``
  on ``(dip, strike)``. Cell ``(i, j)`` slips at ``slip_rate_m_s[pulse_offset[i, j] :
  pulse_offset[i, j] + pulse_samples[i, j]]``, one sample every ``dt_s`` from its
  ``onset_s``. An unoccupied cell, and one whose slip is too small for a pulse, has
  none;
- the pulse's ``dt_s`` and the statistics its models reported in attributes.

:func:`read_fields` rebuilds the fault from ``nodes_km`` and ``chart_nodes_km`` and
ignores the geographic variables, which follow from them. :func:`fields_to_srf` writes the file's
own pulses, and :func:`read_points` lists the file's points as that SRF does, from its
own pulses and geographic variables. A file whose ``format_version`` is missing or
later than :data:`FORMAT_VERSION` is refused. Version 1 had no ``chart_nodes_km``.
"""

import dataclasses
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj

from rupture_generator.errors import RuptureGeneratorError
from rupture_generator.formats.srf import (
    Geography,
    RupturePoints,
    rupture_points,
    write_rupture,
)
from rupture_generator.geometry import Geometry
from rupture_generator.geometry.crs import cell_lon_lat_strike
from rupture_generator.rupture.generator import SegmentRupture
from rupture_generator.rupture.pulses import Pulses, segment_pulses
from rupture_generator.rupture.realisation import Hypocentre, Realisation

if TYPE_CHECKING:
    import xarray as xr

FORMAT_VERSION = 2
"""The layout :func:`write_fields` writes, in the root attribute ``format_version``."""

SUFFIXES = (".h5", ".nc")
"""The suffixes of a fields file."""

_ENGINE = "h5netcdf"
_CELL = ("dip", "strike")
_AXIS = ["east", "north", "depth"]
_FIELDS = {
    "slip_m": "m",
    "rise_time_s": "s",
    "rake_deg": "degree",
    "onset_s": "s",
    "speed_km_s": "km s-1",
    "shear_speed_km_s": "km s-1",
    "density_g_cm3": "g cm-3",
}
"""Each cell field of :class:`SegmentRupture`, with its units."""
_COMPRESSION = {"zlib": True, "complevel": 4}
_SAMPLE_CHUNK = 1 << 20
"""Samples per chunk of ``slip_rate_m_s``: 4 MiB, so a chunk compresses on its own
and a reader of one cell's pulse decompresses little more than it needs."""
_GEOGRAPHY = ("lon_deg", "lat_deg", "strike_deg")
_DERIVED = (*_GEOGRAPHY, "dip_deg", "area_km2")
_PULSES = ("pulse_offset", "pulse_samples", "slip_rate_m_s")
_RESERVED_NAMES = frozenset({"", ".", "..", "segment", "parent"})
"""Names a segment's group cannot take: path components and the root's variables."""

RECORD_ATTRIBUTE = "run_record"
"""The root attribute that holds the record of the run that drew the fields."""


def _segment(
    name: str, rupture: SegmentRupture, transformer: pyproj.Transformer
) -> "tuple[xr.Dataset, dict[str, dict[str, Any]]]":
    """One segment's group, and the encoding of each of its variables."""
    import xarray as xr

    geometry = rupture.geometry
    variables: dict[str, tuple] = {
        field: (_CELL, getattr(rupture, field), {"units": units})
        for field, units in _FIELDS.items()
    }
    variables["occupied"] = (_CELL, geometry.occupied)
    if rupture.beta is not None:
        variables["beta"] = (_CELL, rupture.beta, {"units": "1"})
    variables["nodes_km"] = (
        ("node_dip", "node_strike", "axis"),
        geometry.nodes,
        {"units": "km"},
    )
    if geometry.displaced_from is not None:
        variables["chart_nodes_km"] = (
            ("node_dip", "node_strike", "axis"),
            geometry.chart.nodes,
            {"units": "km"},
        )
    variables["centres_km"] = (_CELL + ("axis",), geometry.centres, {"units": "km"})
    variables["plane_cells"] = ("plane", np.asarray(geometry.plane_cells))
    lon_deg, lat_deg, strike_deg = cell_lon_lat_strike(transformer, geometry)
    variables |= {
        "lon_deg": (_CELL, lon_deg, {"units": "degree_east"}),
        "lat_deg": (_CELL, lat_deg, {"units": "degree_north"}),
        "strike_deg": (_CELL, strike_deg, {"units": "degree"}),
        "dip_deg": (_CELL, geometry.dip_deg, {"units": "degree"}),
        "area_km2": (_CELL, geometry.areas_km2, {"units": "km2"}),
    }
    offset, samples, rates = segment_pulses(name, rupture)
    variables |= {
        "pulse_offset": (_CELL, offset, {"units": "1"}),
        "pulse_samples": (_CELL, samples, {"units": "1"}),
        "slip_rate_m_s": ("sample", rates, {"units": "m s-1"}),
    }
    dataset = xr.Dataset(
        variables,
        coords={"axis": _AXIS},
        attrs={"dt_s": rupture.dt_s, **rupture.statistics},
    )
    encoding: dict[str, dict[str, Any]] = {
        str(key): _COMPRESSION
        for key, variable in dataset.data_vars.items()
        if variable.ndim >= 2
    }
    if rates.size:
        encoding["slip_rate_m_s"] = _COMPRESSION | {
            "chunksizes": (min(rates.size, _SAMPLE_CHUNK),)
        }
    return dataset, encoding


def write_fields(
    path: Path | str,
    realisation: Realisation[SegmentRupture],
    *,
    attrs: Mapping[str, str | int | float] | None = None,
) -> None:
    """Write drawn segments, and what an SRF of them needs, as a DataTree in HDF5.

    The file goes to a hidden sibling of ``path`` first and replaces ``path`` only once
    it's whole. A failed write leaves ``path`` as it was.

    Parameters
    ----------
    path : Path or str
        Where to write the file.
    realisation : Realisation of SegmentRupture
        The drawn fault system.
    attrs : Mapping of str to str, int or float, optional
        More attributes for the root, such as the run's record.

    Raises
    ------
    RuptureGeneratorError
        For a segment name containing ``/``, which separates groups, or one of
        the unusable names ``""``, ``"."``, ``".."``, ``"segment"`` and
        ``"parent"``, or a slipping subfault whose pulse the kernel refuses.
    OSError
        If writing the file fails.
    """
    import xarray as xr

    path = Path(path)
    names = list(realisation)
    awkward = [name for name in names if "/" in name]
    if awkward:
        raise RuptureGeneratorError(
            f"{awkward} contain '/', which separates the groups of {path}"
        )
    reserved = [name for name in names if name in _RESERVED_NAMES]
    if reserved:
        raise RuptureGeneratorError(
            f"{reserved} cannot name groups of {path}: '', '.' and '..' are paths"
            " and 'segment' and 'parent' are variables of the root"
        )
    root_attrs: dict[str, str | int | float] = {
        **(attrs or {}),
        "format_version": FORMAT_VERSION,
        "crs": realisation.crs.to_wkt(),
    }
    if (hypocentre := realisation.hypocentre) is not None:
        root_attrs |= {
            "hypocentre_segment": hypocentre.segment,
            "hypocentre_strike_km": hypocentre.strike_km,
            "hypocentre_dip_km": hypocentre.dip_km,
        }
    variables = {"segment": ("segment", names)}
    if realisation.tree:
        variables["parent"] = (
            "segment",
            [realisation.tree[name] or "" for name in names],
        )
    groups: dict[str, xr.Dataset] = {"/": xr.Dataset(variables, attrs=root_attrs)}
    encoding: dict[str, dict[str, dict]] = {}
    transformer = pyproj.Transformer.from_crs(
        realisation.crs, "EPSG:4326", always_xy=True
    )
    for name, rupture in realisation.items():
        groups[name], encoding[f"/{name}"] = _segment(name, rupture, transformer)
    partial = path.with_name(f".{path.name}.{secrets.token_hex(4)}.partial")
    try:
        xr.DataTree.from_dict(groups).to_netcdf(
            partial, engine=_ENGINE, encoding=encoding
        )
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_fields(path: Path | str) -> Realisation[SegmentRupture]:
    """Read a file :func:`write_fields` wrote.

    Parameters
    ----------
    path : Path or str
        The file.

    Returns
    -------
    Realisation of SegmentRupture
        The drawn fault system.

    Raises
    ------
    RuptureGeneratorError
        If the file lacks a segment, a variable :func:`write_fields` writes or its
        ``format_version``, or its ``format_version`` is later than :data:`FORMAT_VERSION`.
    OSError
        If reading the file fails.
    """
    return _read(path)[0]


def read_points(path: Path | str) -> RupturePoints:
    """Read a fields file's points, as the SRF :func:`fields_to_srf` writes lists them.

    The points' positions, strikes and pulses are the file's own, and their rise
    times and the hypocentre come from the drawn fields, which an SRF cannot hold.

    Parameters
    ----------
    path : Path or str
        The file.

    Returns
    -------
    RupturePoints
        The points in SI, with ``rise_time_s`` set.

    Raises
    ------
    RuptureGeneratorError
        If ``path`` isn't a fields file :func:`read_fields` reads, or its stored
        pulses do not fit its cells or run end to end.
    OSError
        If reading the file fails.
    """
    realisation, pulses, geography, _ = _read(path, stored=True)
    return rupture_points(realisation, pulses=pulses, geography=geography)


def _read(
    path: Path | str, *, stored: bool = False
) -> tuple[Realisation[SegmentRupture], dict[str, Pulses], Geography, str | None]:
    """A fields file's drawn system, its stored pulses and geography if asked, and
    its record.
    """
    import xarray as xr

    path = Path(path)
    with xr.open_datatree(path, engine=_ENGINE) as tree:
        root = tree.dataset
        if "format_version" not in root.attrs:
            raise RuptureGeneratorError(
                f"{path} has no format_version; it is not a fields file"
            )
        version = int(root.attrs["format_version"])
        if not 1 <= version <= FORMAT_VERSION:
            raise RuptureGeneratorError(
                f"{path} is a version {version} fields file, and this version of "
                f"rupture-generator reads up to version {FORMAT_VERSION}"
            )
        try:
            names = [str(name) for name in root["segment"].values]
            segments = {}
            pulses = {}
            geography = {}
            for name in names:
                group = tree[name].dataset
                missing = [v for v in (*_DERIVED, *_PULSES) if v not in group.data_vars]
                if missing:
                    raise KeyError(f"{name}/{missing[0]}")
                geometry = Geometry(
                    nodes=group["nodes_km"].values,
                    occupied=group["occupied"].values.astype(bool),
                    plane_cells=tuple(int(n) for n in group["plane_cells"].values),
                )
                if "chart_nodes_km" in group:
                    chart = dataclasses.replace(
                        geometry, nodes=group["chart_nodes_km"].values
                    )
                    geometry = dataclasses.replace(geometry, displaced_from=chart)
                values: dict[str, Any] = {f: group[f].values for f in _FIELDS}
                attrs = {k: float(v) for k, v in group.attrs.items()}
                segments[name] = SegmentRupture(
                    geometry=geometry,
                    **values,
                    dt_s=attrs.pop("dt_s"),
                    beta=group["beta"].values if "beta" in group else None,
                    statistics=attrs,
                )
                if stored:
                    pulses[name] = Pulses(*(group[v].values for v in _PULSES))
                    lon, lat, strike = (group[v].values for v in _GEOGRAPHY)
                    geography[name] = (lon, lat, strike)
            parents = (
                {
                    name: str(parent) or None
                    for name, parent in zip(names, root["parent"].values, strict=True)
                }
                if "parent" in root
                else {}
            )
            hypocentre = (
                Hypocentre(
                    str(root.attrs["hypocentre_segment"]),
                    float(root.attrs["hypocentre_strike_km"]),
                    float(root.attrs["hypocentre_dip_km"]),
                )
                if "hypocentre_segment" in root.attrs
                else None
            )
            crs = pyproj.CRS.from_wkt(str(root.attrs["crs"]))
            record = (
                str(root.attrs[RECORD_ATTRIBUTE])
                if RECORD_ATTRIBUTE in root.attrs
                else None
            )
        except KeyError as error:
            raise RuptureGeneratorError(
                f"{path} has no {error}; it is not a fields file"
            ) from error
    return Realisation(segments, crs, hypocentre, parents), pulses, geography, record


def fields_to_srf(source: Path | str, destination: Path | str) -> None:
    """Write the SRF of the rupture stored in a fields file.

    The SRF's slip rates are the file's own pulses, and its header comments keep the
    file's record of the draw.

    Parameters
    ----------
    source : Path or str
        The fields file :func:`write_fields` wrote.
    destination : Path or str
        Where to write the SRF.

    Raises
    ------
    RuptureGeneratorError
        If ``source`` isn't a fields file, its stored pulses do not fit its cells or
        run end to end, or the pulse kernel refuses a pulse.
    OSError
        If reading or writing a file fails.
    """
    realisation, pulses, _, record = _read(source, stored=True)
    write_rupture(
        str(destination),
        realisation,
        comments=() if record is None else record.splitlines(),
        pulses=pulses,
    )


__all__ = [
    "FORMAT_VERSION",
    "RECORD_ATTRIBUTE",
    "SUFFIXES",
    "fields_to_srf",
    "read_fields",
    "read_points",
    "write_fields",
]
