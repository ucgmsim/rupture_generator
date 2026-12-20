"""Rough faults: a chart with its nodes moved by a self-affine height field.

A rough fault is a curved fault. :func:`~rupture_generator.rupture.generator.generate`
roughens every segment before it draws anything, and then draws on the rough fault as on
any curved one. Nothing after that knows it's rough. It doesn't flatten the rough surface again: the moved grid is already a
sheet of it. At :class:`SelfAffineRoughness`'s Broadband Platform settings, on a 15 by
40 km fault in 100 m cells, the grid is within 1.4% of the surface's lengths over 95% of
its triangles, against the 5% a curved fault's sheet may have.
"""

import dataclasses
import functools
from typing import Protocol

import numpy as np

from rupture_generator.errors import RuptureGeneratorError
from rupture_generator.geometry import Geometry
from rupture_generator.geometry.geometry import bordering
from rupture_generator.sampling import Covariance, Grid, Sampler, VonKarman, sampler


class RoughnessModel(Protocol):
    """Makes a rough fault of a smooth one."""

    def __call__(self, chart: Geometry, rng: np.random.Generator) -> Geometry:
        """Draw a rough fault.

        Parameters
        ----------
        chart : Geometry
            The smooth fault.
        rng : numpy.random.Generator
            The roughness's own generator.

        Returns
        -------
        Geometry
            The rough fault, with the chart's cells and planes, or ``chart`` itself.
        """
        ...


@functools.lru_cache(maxsize=128)
def _node_sampler(chart: Geometry, hurst: float, length_km: float) -> Sampler:
    """Von Karman noise at a chart's nodes, embedded once per chart."""
    strike_km, dip_km = chart.spacing_km
    rows, columns = chart.cells
    return sampler(
        Grid((rows + 1, columns + 1), (dip_km, strike_km)),
        [Covariance(VonKarman(hurst), (length_km, length_km))],
    )


def _levelled(surface: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """A node field less its mean, and its mean slope each way, over the fault's cells.

    The rough fault's mean normal is then the chart's. A vertical fault stays vertical on
    average, and which side of it hangs doesn't depend on the draw.
    """
    down = np.diff(surface, axis=0)
    along = np.diff(surface, axis=1)
    i, j = np.indices(surface.shape)
    level = (
        surface
        - i * np.mean(0.5 * (down[:, :-1] + down[:, 1:])[occupied])
        - j * np.mean(0.5 * (along[:-1] + along[1:])[occupied])
    )
    return level - np.mean(level[bordering(occupied, (0, 1))])


@dataclasses.dataclass(frozen=True)
class SelfAffineRoughness:
    """A self-affine rough fault, smooth by default.

    The height off the chart is von Karman noise at the chart's nodes, at Hurst
    exponent ``H`` and correlation length ``a = maximum_wavelength_km / 2 pi``. Its
    power spectrum ``(1 + 4 pi^2 k^2 a^2)^-(H+1)``, ``k`` in cycles per kilometre, is a
    power law past the corner wavelength ``2 pi a``: Shi & Day's (2013, JGR 118,
    1122-1141) self-affine fault. Its standard deviation is
    ``amplitude_ratio * maximum_wavelength_km``, their amplitude-to-wavelength ratio
    ``alpha``. The SCEC Broadband Platform runs genslip v5.6.3 with
    ``alpha_rough=0.005``, ``lambda_max=25`` and genslip's ``H = 1``. The grid is the
    short-wavelength edge.

    The model removes the height's mean and mean slope, so roughness neither shifts nor
    turns a segment as a whole. Each
    node moves by the height along its normal, or with ``keep_depth`` horizontally by
    as much as makes the same height along the normal, which keeps every node at its
    chart depth. That takes ``1 / sin(dip)`` of the height, too much for a shallow
    megathrust, but no point near the ground rises out of it.

    Attributes
    ----------
    amplitude_ratio : float
        Shi & Day's ``alpha``. Zero leaves the fault smooth.
    maximum_wavelength_km : float
        The corner wavelength ``2 pi a``, in kilometres.
    hurst : float
        The Hurst exponent, in ``(0, 1]``. One is self-similar.
    keep_depth : bool
        Move nodes horizontally, keeping their depth.
    """

    amplitude_ratio: float = 0.0
    maximum_wavelength_km: float = 25.0
    hurst: float = 1.0
    keep_depth: bool = False

    def __post_init__(self) -> None:
        """Refuse a ratio or wavelength out of range or infinite, or an unusable Hurst."""
        if not (np.isfinite(self.amplitude_ratio) and self.amplitude_ratio >= 0.0):
            raise RuptureGeneratorError(
                "an amplitude ratio is a non-negative number,"
                f" got {self.amplitude_ratio}"
            )
        if not (
            np.isfinite(self.maximum_wavelength_km) and self.maximum_wavelength_km > 0.0
        ):
            raise RuptureGeneratorError(
                "a wavelength is a positive finite length,"
                f" got {self.maximum_wavelength_km} km"
            )
        VonKarman(self.hurst)

    def __call__(self, chart: Geometry, rng: np.random.Generator) -> Geometry:
        """Draw a rough fault.

        Parameters
        ----------
        chart : Geometry
            The smooth fault.
        rng : numpy.random.Generator
            The roughness's own generator.

        Returns
        -------
        Geometry
            The rough fault. Nodes that border no fault cell stay where they are.

        Raises
        ------
        RuptureGeneratorError
            If a fault with a horizontal node asks to keep depth: no horizontal
            move takes that node off its plane.
        """
        if self.amplitude_ratio == 0.0:
            return chart
        length_km = self.maximum_wavelength_km / (2.0 * np.pi)
        surface, _ = _node_sampler(chart, self.hurst, length_km).draw(rng)
        fault = bordering(chart.occupied, (0, 1))
        height_km = (
            self.amplitude_ratio
            * self.maximum_wavelength_km
            * _levelled(surface, chart.occupied)
        )
        direction = normal = chart.node_normals
        if self.keep_depth:
            level = normal * np.array([1.0, 1.0, 0.0])
            reach = np.sum(level * normal, axis=-1, keepdims=True)
            if not np.all(reach[fault] > 0.0):
                raise RuptureGeneratorError(
                    "a horizontal node can't keep its depth and leave the chart"
                )
            direction = np.divide(
                level, reach, out=np.zeros_like(level), where=reach > 0.0
            )
        return dataclasses.replace(
            chart, nodes=chart.nodes + height_km[..., None] * direction
        )


__all__ = ["RoughnessModel", "SelfAffineRoughness"]
