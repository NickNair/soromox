# ruff: noqa: UP018
"""Reference locations shared by ordinary sampling, Jets and tape recordings."""

from typing import NamedTuple

import numpy as np
import warp as wp

from ...common.buffers import array, material_points


class PointSampleLocations(NamedTuple):
    """Coordinates attached to a segment as its physical length changes.

    Attributes:
        segments: Segment index of each material point.
        fractions: Normalized distance from the segment entrance.
    """

    segments: wp.array
    fractions: wp.array


class CellSampleLocations(NamedTuple):
    """Fixed locations for sampling a joint and cell chain.

    Attributes:
        segments: Segment containing the sample.
        cells: Cell containing the sample within its segment.
        fractions: Normalized distance within the segment.
    """

    segments: wp.array
    cells: wp.array
    fractions: wp.array


def _locations(lengths, points):
    """Assign a shared segment boundary to the preceding segment.

    Args:
        lengths: Reference segment lengths.
        points: Reference distances from the base in metres.

    Returns:
        Host segment indices and their local fractions.
    """
    lengths = np.asarray(lengths)
    starts = np.r_[0.0, np.cumsum(lengths)]
    samples = material_points(points, starts[-1])
    segments = np.clip(
        np.searchsorted(starts, samples, side="left") - 1, 0, len(lengths) - 1
    )
    fractions = np.clip((samples - starts[segments]) / lengths[segments], 0.0, 1.0)
    return segments, fractions


def prepare_point_sample_locations(lengths, points, device):
    """Bind normalized PCS points to the reference rod.

    Args:
        lengths: Reference segment lengths.
        points: Reference distances in metres.
        device: Target Warp device.

    Returns:
        Device segment indices and fractions.
    """
    return PointSampleLocations(
        *(array(x, device) for x in _locations(lengths, points))
    )


def prepare_cell_sample_locations(lengths, grid, points, device):
    """Locate reference samples, using the right cell at an internal boundary.

    Args:
        lengths: Reference segment lengths.
        grid: Normalized cell boundaries including both segment ends.
        points: Reference distances in metres.
        device: Target Warp device.

    Returns:
        Device indices and fractions for the final partial step.
    """
    segments, fractions = _locations(lengths, points)
    grid = np.asarray(grid)
    cells = np.clip(
        (grid[segments] <= fractions[:, None]).sum(axis=1) - 1, 0, grid.shape[1] - 2
    )
    return CellSampleLocations(
        array(segments, device), array(cells, device), array(fractions, device)
    )


@wp.func
def _sample_interval(s: wp.float64, starts: wp.array[wp.float64], count: int):
    """Find the clamped segment index for a material sample.

    Args:
        s: Physical sample abscissa [m].
        starts: Cumulative segment starts, including the terminal boundary.
        count: Number of segments.

    Returns:
        Segment index. Derivatives apply within a segment.
    """
    segment = int(0)
    for i in range(count + 1):
        if s > starts[i]:
            segment = i
    return wp.max(0, wp.min(segment, count - 1))


@wp.func
def _sample_cell(
    s_normalized: wp.float64, points: wp.array2d[wp.float64], segment: int, count: int
):
    """Find the clamped integration cell of a normalized material coordinate.

    Args:
        s_normalized: Normalized coordinate in the segment.
        points: Per-segment normalized integration boundaries.
        segment: Selected segment index.
        count: Number of integration cells.

    Returns:
        Cell index. Derivatives apply within a cell.
    """
    cell = int(0)
    for i in range(count + 1):
        if s_normalized >= points[segment, i]:
            cell = i
    return wp.max(0, wp.min(cell, count - 1))
