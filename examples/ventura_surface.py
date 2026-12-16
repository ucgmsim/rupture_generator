"""Weld the Pitas Point-Ventura thrust into one GOCAD TSurf from the SCEC CFM.

The surfaces are three of the preferred faults of the SCEC Community Fault Model 7.0:

    Plesch, A. et al. (2007). Community Fault Model (CFM) for Southern California.
    Bulletin of the Seismological Society of America 97(6), 1793-1802.
    https://doi.org/10.1785/0120050211
    Data: https://doi.org/10.5281/zenodo.13685611 (CFM7.0_release_2024.zip, BSD-3-Clause)

They are the eastern Pitas Point fault, the Ventura fault and the link between them.
Their native meshes share every vertex along their two common edges, so dropping the
repeated vertices joins them into one sheet. The CFM's regular 500, 1000 and 2000 m
meshes share only a few of those vertices and don't join. The output keeps the CFM's
coordinates, UTM zone 11N on NAD27 (EPSG:26711).

Run it from the repository's environment, on the unzipped archive, as::

    uv run python examples/ventura_surface.py CFM7.0/obj/preferred/native examples/cfm/Ventura.ts.gz
"""

import gzip
import sys
from pathlib import Path

import numpy as np

from rupture_generator.geometry.surface import read_tsurf

SHEETS = (
    "WTRA-NCVS-PPTV-Pitas_Point_fault_east-CFM6",
    "WTRA-NCVS-PPTV-Pitas_Point_Ventura_fault_link-CFM6",
    "WTRA-NCVS-VNTB-Ventura_fault-CFM6",
)
"""The sheets to join, west to east."""

NAME = "Ventura"


def facing_down(vertices_km: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The triangles wound so their summed normal points down, as depth does.

    Neighbouring sheets may be wound opposite ways, and one sheet has one winding.
    """
    a, b, c = np.moveaxis(vertices_km[triangles], 1, 0)
    down = np.cross(b - a, c - a)[:, 2].sum()
    return triangles if down > 0.0 else triangles[:, ::-1]


def main(native: Path, output: Path) -> None:
    """Join the sheets in ``native`` and write them to ``output``."""
    vertices, triangles, count = [], [], 0
    for sheet in SHEETS:
        with (native / f"{sheet}.ts").open() as handle:
            vertices_km, corners = read_tsurf(handle)[sheet]
        vertices.append(vertices_km)
        triangles.append(facing_down(vertices_km, corners) + count)
        count += len(vertices_km)
    # The shared vertices are equal to the last digit the files hold.
    welded_km, index = np.unique(np.concatenate(vertices), axis=0, return_inverse=True)
    corners = index.ravel()[np.concatenate(triangles)]

    lines = [
        "GOCAD TSurf 1",
        "HEADER {",
        f"name:{NAME}",
        "}",
        "GOCAD_ORIGINAL_COORDINATE_SYSTEM",
        "NAME Default",
        'AXIS_NAME "X" "Y" "Z"',
        'AXIS_UNIT "m" "m" "m"',
        "ZPOSITIVE Elevation",
        "END_ORIGINAL_COORDINATE_SYSTEM",
        "TFACE",
    ]
    lines += [
        f"VRTX {i} {1000.0 * x:.3f} {1000.0 * y:.3f} {-1000.0 * z:.3f}"
        for i, (x, y, z) in enumerate(welded_km, start=1)
    ]
    lines += [f"TRGL {a} {b} {c}" for a, b, c in corners + 1]
    lines += ["END", ""]
    # No timestamp, so the same archive gives the same bytes.
    output.write_bytes(gzip.compress("\n".join(lines).encode(), mtime=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
