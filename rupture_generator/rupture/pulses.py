"""Slip-rate pulses: each subfault's slip rate in time, synthesised and indexed.

A subfault's pulse follows from its slip, its rise time and its pulse shape.
:func:`synthesise` calls the kernel that makes them, and :class:`Pulses` holds a
segment's, indexed from its chart's cells. The fields file stores a :class:`Pulses`
and the SRF writer lays one out point by point, so neither format owns them.
"""

from typing import NamedTuple

import numpy as np

from rupture_generator._kernels import synthesise_pulses
from rupture_generator.errors import RuptureGeneratorError
from rupture_generator.geometry import Geometry
from rupture_generator.rupture.generator import SegmentRupture


class Pulses(NamedTuple):
    """A segment's slip-rate pulses, indexed from its chart's cells.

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
    """Subfaults' slip-rate pulses, in single precision.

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


def check_pulses(name: str, pulses: Pulses, geometry: Geometry) -> None:
    """Refuse pulses that do not fit the chart or each other.

    Parameters
    ----------
    name : str
        The segment, for an error message.
    pulses : Pulses
        The pulses to check.
    geometry : Geometry
        The segment's chart.

    Raises
    ------
    RuptureGeneratorError
        If ``offset`` or ``samples`` is not shaped as the chart's cells, a sample
        count is negative, the sample counts do not add up to the slip rate's
        length, or the offsets are not the exclusive cumulative sum of the counts in
        C order.
    """
    samples = np.asarray(pulses.samples)
    if (
        np.shape(pulses.offset) != geometry.cells
        or samples.shape != geometry.cells
        or np.ndim(pulses.slip_rate_m_s) != 1
    ):
        raise RuptureGeneratorError(
            f"{name}: pulses are not shaped as its {geometry.cells} cells"
        )
    if np.any(samples < 0):
        raise RuptureGeneratorError(f"{name}: a pulse has a negative sample count")
    if int(samples.sum()) != np.size(pulses.slip_rate_m_s):
        raise RuptureGeneratorError(
            f"{name}: pulses count {int(samples.sum())} samples, and their "
            f"slip rate holds {np.size(pulses.slip_rate_m_s)}"
        )
    exclusive = np.cumsum(samples) - samples.ravel()
    if not np.array_equal(np.ravel(pulses.offset), exclusive):
        raise RuptureGeneratorError(
            f"{name}: pulse offsets do not run end to end in C order"
        )


def segment_pulses(name: str, rupture: SegmentRupture) -> Pulses:
    """Synthesise a drawn segment's pulses, one for each occupied cell.

    Parameters
    ----------
    name : str
        The segment, for an error message.
    rupture : SegmentRupture
        The drawn segment.

    Returns
    -------
    Pulses
        The occupied cells' rows end to end in C order. A cell off the fault, or one
        whose slip is too small to resolve, has no samples.

    Raises
    ------
    RuptureGeneratorError
        For a slipping subfault whose rise time rounds to no samples at the
        segment's ``dt_s``, or a ``beta`` outside ``(0, 0.5]``.
    """
    occupied = rupture.geometry.occupied
    beta = rupture.beta
    row_offsets, rates = synthesise(
        name,
        rupture.slip_m[occupied],
        rupture.rise_time_s[occupied],
        rupture.dt_s,
        None if beta is None else beta[occupied],
    )
    samples = np.zeros(occupied.shape, dtype=np.int64)
    samples[occupied] = np.diff(row_offsets)
    offset = (np.cumsum(samples) - samples.ravel()).reshape(samples.shape)
    return Pulses(offset, samples, rates)


__all__ = ["Pulses", "check_pulses", "segment_pulses", "synthesise"]
