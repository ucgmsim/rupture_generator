"""Fault geometry: one chart type, and the GeoJSON sections and surfaces that build it."""

from rupture_generator.geometry.crs import check_coverage, projected_crs
from rupture_generator.geometry.geojson import (
    ALIAS_SETS,
    NSHM_ALIASES,
    PROPERTIES,
    Segment,
    geometry_from_geojson,
)
from rupture_generator.geometry.geometry import (
    CellArray,
    CellMask,
    CellSelection,
    Geometry,
    NodeArray,
)
from rupture_generator.geometry.surface import (
    flatten,
    geometry_from_tsurf,
    read_tsurf,
    surface_chart,
)

__all__ = [
    "ALIAS_SETS",
    "NSHM_ALIASES",
    "PROPERTIES",
    "CellArray",
    "CellMask",
    "CellSelection",
    "Geometry",
    "NodeArray",
    "Segment",
    "check_coverage",
    "flatten",
    "geometry_from_geojson",
    "geometry_from_tsurf",
    "projected_crs",
    "read_tsurf",
    "surface_chart",
]
