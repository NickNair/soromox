# ruff: noqa: UP018
"""Sample SE(2) poses and world Jacobians from retained cell entrances."""

import warp as wp

from ...common.magnus import magnus_increment, magnus_jacobian_action, magnus_weights
from ...common.se2 import (
    _constant_strain_operators,
    _rotate_planar_vector,
    planar_pose_step,
)
from ..basis import _unscaled_column
from ..cells.grid import PlanarCellData
from .locations import _sample_cell, _sample_interval


@wp.struct
class PlanarCellSamplesData:
    """Reference geometry for full and partial cell evaluation.

    Attributes:
        base: Fixed mount in yaw, x, y order.
        starts: Reference segment boundaries in metres.
        points: Cell boundaries within each segment.
        first: Packed index of the first link cell after each joint.
        rows: Authored basis component indices in spatial order.
        family: Basis family per segment.
        active: Active strain components.
        orders: Basis orders in the authored layout.
        magnus: Two Gauss nodes on the unit interval.
        scaled: Normalize angular basis rows by the current segment length.
    """

    base: wp.vec3d
    starts: wp.array[wp.float64]
    points: wp.array2d[wp.float64]
    first: wp.array[wp.int32]
    rows: wp.array2d[wp.int32]
    family: wp.array[wp.int32]
    active: wp.array2d[wp.float64]
    orders: wp.array2d[wp.float64]
    magnus: wp.array[wp.float64]
    scaled: bool


@wp.struct
class PlanarCellParameters:
    """Arrays that can change between evaluations without changing topology.

    Attributes:
        segment_lengths: Lengths in metres.
        link_basis_z1_values: First scaled basis sample per local column.
        link_basis_z2_values: Second scaled basis sample per local column.
        weighted_masses: Authored spatial inertia rows including quadrature weights.
    """

    segment_lengths: wp.array[wp.float64]
    link_basis_z1_values: wp.array2d[wp.float64]
    link_basis_z2_values: wp.array2d[wp.float64]
    weighted_masses: wp.array2d[wp.float64]


@wp.func
def partial_basis(
    data: PlanarCellSamplesData,
    segment: int,
    slot: int,
    start: wp.float64,
    width: wp.float64,
):
    """Evaluate both basis samples on the shortened interval.

    Args:
        data: Basis metadata in the original component order.
        segment: Link containing the sample.
        slot: Local basis column.
        start: Fraction at the cell entrance.
        width: Fraction of the link traversed inside this cell.

    Returns:
        Planar component and unscaled values at the two Magnus nodes.
    """
    axis = data.rows[segment, slot] - 2
    first = _unscaled_column(
        data.family,
        data.active,
        data.orders,
        data.rows,
        segment,
        slot,
        start + data.magnus[0] * width,
    )
    second = _unscaled_column(
        data.family,
        data.active,
        data.orders,
        data.rows,
        segment,
        slot,
        start + data.magnus[1] * width,
    )
    return axis, first, second


@wp.func
def _basis(
    data: PlanarCellSamplesData,
    segment: int,
    slot: int,
    start: wp.float64,
    width: wp.float64,
    length: wp.float64,
):
    """Construct the two planar basis vectors for a partial cell.

    Args:
        data: Sample geometry.
        segment: Link index.
        slot: Local column.
        start: Cell entrance fraction.
        width: Partial interval fraction.
        length: Current physical segment length.

    Returns:
        Two scaled planar vectors, both zero for padding.
    """
    axis, a, b = partial_basis(data, segment, slot, start, width)
    left, right = wp.vec3d(), wp.vec3d()
    if axis >= 0:
        scale = wp.float64(1.0)
        if axis == 0 and data.scaled:
            scale = wp.float64(1.0) / length
        left[axis] = scale * a
        right[axis] = scale * b
    return left, right


@wp.func
def _strain_pair(
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    q: wp.array2d[wp.float64],
    e: int,
    node: int,
    segment: int,
    start: wp.float64,
    width: wp.float64,
    length: wp.float64,
):
    """Isolate the basis sum so reverse replay reconstructs the complete strain.

    Args:
        data: Reference basis.
        grid: Complete chain.
        q: Configurations.
        e: Batch row.
        node: Cell entrance.
        segment: Segment index.
        start: Fraction at the cell entrance.
        width: Fraction covered by the partial step.
        length: Current link length.

    Returns:
        The two planar strains at the shortened interval’s Gauss nodes.
    """
    x = wp.vec3d(grid.reference[node, 0])
    y = wp.vec3d(grid.reference[node, 1])
    for i in range(grid.columns.shape[1]):
        a, b = _basis(data, segment, i, start, width, length)
        value = q[e, grid.columns[node, i]]
        x += a * value
        y += b * value
    return x, y


@wp.kernel
def sample_cells(
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    models: wp.array[PlanarCellParameters],
    q: wp.array2d[wp.float64],
    poses: wp.array2d[wp.vec3d],
    columns: wp.array3d[wp.vec3d],
    distances: wp.array2d[wp.float64],
    segments: wp.array[wp.int32],
    cells: wp.array[wp.int32],
    fractions: wp.array[wp.float64],
    out: wp.array3d[wp.float64],
    jac: wp.array4d[wp.float64],
):
    """Complete the last cell and express each requested quantity in world axes.

    Args:
        data: Sample geometry.
        grid: Joint and cell topology through the tip.
        models: Shared or per-state physical arrays.
        q: Configuration rows.
        poses: World poses at node entrances.
        columns: Body Jacobians at the same entrances.
        distances: Runtime abscissae, or None for fixed samples.
        segments: Fixed segment indices.
        cells: Fixed cell indices.
        fractions: Fixed normalized segment positions.
        out: Principal yaw and XY destinations, if requested.
        jac: Inertial Jacobian destinations, if requested.

    Returns:
        None. Writes one sample per thread.
    """
    e, p = wp.tid()
    model = models[0 if models.shape[0] == 1 else e]
    segment, cell, fraction = int(0), int(0), wp.float64(0.0)
    if distances:
        s = distances[e, p]
        segment = _sample_interval(s, data.starts, data.first.shape[0])
        fraction = wp.clamp(
            (s - data.starts[segment]) / model.segment_lengths[segment],
            wp.float64(0.0),
            wp.float64(1.0),
        )
        cell = _sample_cell(fraction, data.points, segment, data.points.shape[1] - 1)
    else:
        segment = segments[p]
        cell = cells[p]
        fraction = fractions[p]
    node = data.first[segment] + cell
    start = data.points[segment, cell]
    width = fraction - start
    length = model.segment_lengths[segment]
    x, y = _strain_pair(data, grid, q, e, node, segment, start, width, length)
    h, k = magnus_weights(width * length)
    omega = magnus_increment(x, y, h, k)
    parent = poses[e, node]
    pose = planar_pose_step(
        parent[0], parent[1], parent[2], omega, wp.float64(1.0), wp.float64(0.0)
    )
    if out:
        out[e, p, 0] = wp.atan2(wp.sin(pose[0]), wp.cos(pose[0]))
        out[e, p, 1] = pose[1]
        out[e, p, 2] = pose[2]
    if jac:
        X, T, _, _ = _constant_strain_operators(
            omega, wp.vec3d(), wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)
        )
        for col in range(q.shape[1]):
            twist = X * columns[e, col, node]
            base = 3 if grid.floating else 0
            if col >= base:
                span = grid.ranges[col - base]
                if node >= span[0] and node < span[0] + span[1]:
                    a, b = _basis(data, segment, span[2], start, width, length)
                    twist += T * magnus_jacobian_action(x, y, a, b, h, k)
            world = _rotate_planar_vector(pose[0], twist)
            for r in range(3):
                jac[e, p, r, col] = world[r]
