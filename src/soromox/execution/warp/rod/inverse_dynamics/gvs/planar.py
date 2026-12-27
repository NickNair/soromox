# ruff: noqa: UP018
"""Analytical SE(2) inertial forces and JVPs for an ordered GVS cell grid.

The model supplies two affine strain samples per cell. Form the local motion
at all cells in parallel, run the same ordered sweeps as SE(3), then project
the sample wrenches onto the supplied basis. Only the sweeps depend on the
preceding cell. Direction row e * D + d belongs to state e.
"""

from collections.abc import Callable

import numpy as np
import warp as wp

from ....common.buffers import array
from ....common.magnus import (
    magnus_acceleration,
    magnus_kinematics,
)
from ....common.motion_subspace.se2 import (
    local_motion_directional_derivatives,
    wrench_projection_directional_derivative,
)
from ...operands import PlanarCellOperands
from ..common import direction_rows, prepare_launch
from ..planar_motion import local_motion
from . import chain

wp.set_module_options({"enable_backward": False})


@wp.struct
class PlanarInertialForceAndJVPData:
    """Inputs and private workspace of one planar cell launch.

    The node state, motion and direction fields use the shared chain layout.
    The two SE(2) matrices store the inverse adjoint and left Jacobian.
    Each active node maps to one joint or link. Columns map local basis
    entries to input columns including any base offset. Each range gives the
    first node, node count and local column for one internal coordinate.
    """

    floating: bool
    columns: wp.array2d[wp.int32]
    ranges: wp.array[wp.vec3i]
    lengths: wp.array[wp.float64]
    reference: wp.array2d[wp.vec3d]
    basis: wp.array3d[wp.vec3d]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.vec3d]
    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    a: wp.array2d[wp.float64]
    dq: wp.array2d[wp.float64]
    dv: wp.array2d[wp.float64]
    da: wp.array2d[wp.float64]
    node_transform: wp.array2d[wp.mat33d]
    node_jacobian: wp.array2d[wp.mat33d]
    node_state: wp.array3d[wp.vec3d]
    node_directions: wp.array3d[wp.vec3d]
    node_motion: wp.array3d[wp.vec3d]
    node_force_directions: wp.array2d[wp.vec3d]
    projection: wp.array3d[wp.vec3d]
    projection_directions: wp.array3d[wp.vec3d]
    root_wrench: wp.array[wp.vec3d]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]


@wp.func
def _samples(
    data: PlanarInertialForceAndJVPData,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    a: wp.array2d[wp.float64],
    row: int,
    node: int,
):
    """Apply each basis column once to all three inputs at both Gauss nodes.

    Args:
        data: Ordered nodes with a fixed strain basis.
        q: Configurations or their directions.
        v: Velocities or their directions.
        a: Accelerations or their directions.
        row: State or direction row.
        node: Joint or cell index.

    Returns:
        Both samples of strain, rate and acceleration excluding the reference.
    """
    q1, q2 = wp.vec3d(), wp.vec3d()
    v1, v2 = wp.vec3d(), wp.vec3d()
    a1, a2 = wp.vec3d(), wp.vec3d()
    for i in range(data.basis.shape[2]):
        index = data.columns[node, i]
        first = data.basis[node, 0, i]
        second = data.basis[node, 1, i]
        q1 += first * q[row, index]
        q2 += second * q[row, index]
        v1 += first * v[row, index]
        v2 += second * v[row, index]
        a1 += first * a[row, index]
        a2 += second * a[row, index]
    return q1, q2, v1, v2, a1, a2


@wp.func
def _state_terms(data: PlanarInertialForceAndJVPData, state: int, node: int):
    """Evaluate one cell exponential and its local motion.

    Args:
        data: Strain basis, reference strains, lengths and state arrays.
        state: Primal state row.
        node: Cell index.

    Returns:
        None. Caches the transform, Jacobian, motion and samples.
    """
    xi1, xi2, v1, v2, a1, a2 = _samples(data, data.q, data.v, data.a, state, node)
    xi1 += data.reference[node, 0]
    xi2 += data.reference[node, 1]
    omega, rate, alpha, weight = magnus_kinematics(
        xi1, xi2, v1, v2, data.lengths[node], 0
    )
    acc = magnus_acceleration(xi1, xi2, v1, v2, a1, a2, alpha, weight)
    transform, jacobian, velocity, acceleration = local_motion(omega, rate, acc)
    data.node_transform[state, node] = transform
    data.node_jacobian[state, node] = jacobian
    data.node_state[state, node, chain.SCALARS] = wp.vec3d(
        alpha, weight, wp.float64(0.0)
    )
    chain.store_node_state(
        data,
        state,
        node,
        omega,
        rate,
        acc,
        velocity,
        acceleration,
        xi1,
        xi2,
        v1,
        v2,
        a1,
        a2,
    )


@wp.func
def _direction_terms(data: PlanarInertialForceAndJVPData, row: int, node: int):
    """Propagate one seed through the local cell motion.

    Args:
        data: Prepared cell state and seed inputs.
        row: Direction row.
        node: Cell index.

    Returns:
        None. Writes twist, pose, motion and strain variations for the sweep.
    """
    state = row // chain.directions_per_state(data)
    q1, q2, v1, v2, a1, a2 = _samples(data, data.dq, data.dv, data.da, row, node)
    domega, drate, dacc = chain.cell_directions(
        data, state, node, q1, q2, v1, v2, a1, a2
    )
    pose, dv, da = local_motion_directional_derivatives(
        data.node_state[state, node, chain.OMEGA],
        data.node_state[state, node, chain.OMEGA_DOT],
        data.node_state[state, node, chain.OMEGA_DDOT],
        domega,
        drate,
        dacc,
    )
    data.node_directions[row, node, chain.OMEGA_DIRECTION] = domega
    data.node_directions[row, node, chain.POSE_DIRECTION] = pose
    data.node_directions[row, node, chain.VELOCITY_DIRECTION] = dv
    data.node_directions[row, node, chain.ACCELERATION_DIRECTION] = da
    data.node_directions[row, node, chain.SAMPLE1_DIRECTION] = q1
    data.node_directions[row, node, chain.SAMPLE2_DIRECTION] = q2


_state_chain = chain.make_chain_sweep(planar=True, write_state=True, directional=False)
_direction_chain = chain.make_chain_sweep(
    planar=True, write_state=False, directional=True
)
_single_chain = chain.make_chain_sweep(planar=True, write_state=True, directional=True)


@wp.kernel
def _state_terms_kernel(data: PlanarInertialForceAndJVPData):
    """Prepare local terms per state and cell.

    Args:
        data: Ordered cells and state rows.

    Returns:
        None. Writes cached local motion and transform data.
    """
    state, node = wp.tid()
    _state_terms(data, state, node)


@wp.kernel
def _direction_terms_kernel(data: PlanarInertialForceAndJVPData):
    """Differentiate local motion per seed and cell.

    Args:
        data: Cached cell state and directional inputs.

    Returns:
        None. Stores the local directional terms.
    """
    row, node = wp.tid()
    _direction_terms(data, row, node)


@wp.kernel
def _single_terms_kernel(data: PlanarInertialForceAndJVPData):
    """Prepare one direction together with its primal cell.

    Args:
        data: Cell inputs with one seed per state.

    Returns:
        None. Writes primal and directional motion data.
    """
    state, node = wp.tid()
    _state_terms(data, state, node)
    _direction_terms(data, state, node)


@wp.kernel
def _state_chain_kernel(data: PlanarInertialForceAndJVPData):
    """Sweep each primal state in cell order.

    Args:
        data: Local terms and weighted inertias.

    Returns:
        None. Stores the composite wrenches and any floating base effort.
    """
    _state_chain(data, wp.tid(), 0)


@wp.kernel
def _direction_chain_kernel(data: PlanarInertialForceAndJVPData):
    """Differentiate the ordered motion and wrench sweeps.

    Args:
        data: Local motion variations and cached state wrenches.

    Returns:
        None. Stores composite wrench variations and any base effort variation.
    """
    _direction_chain(data, wp.tid(), 0)


@wp.kernel
def _single_chain_kernel(data: PlanarInertialForceAndJVPData):
    """Sweep the state and one variation together.

    Args:
        data: Local terms, inertias and one seed per state.

    Returns:
        None. Stores wrenches and their variations, including any base effort.
    """
    _single_chain(data, wp.tid(), 0)


@wp.kernel
def _projection_kernel(data: PlanarInertialForceAndJVPData):
    """Pull composite wrenches back through the SE(2) and Magnus maps.

    Args:
        data: Cell Jacobians, composite wrenches and their variations.

    Returns:
        None. Writes the two sample projections and their variations.
    """
    row, node = wp.tid()
    directions = chain.directions_per_state(data)
    state = row // directions
    transpose = wp.transpose(data.node_jacobian[state, node])
    dwrench = data.node_force_directions[row, node]
    wrench = data.node_motion[state, node, chain.WRENCH]
    value = transpose * wrench
    tangent = transpose * dwrench + wrench_projection_directional_derivative(
        data.node_state[state, node, chain.OMEGA],
        wrench,
        data.node_directions[row, node, chain.OMEGA_DIRECTION],
    )
    alpha = data.node_state[state, node, chain.SCALARS][0]
    chain.project_cell(data, state, row, node, value, tangent, alpha)


@wp.kernel
def _coordinates_kernel(data: PlanarInertialForceAndJVPData):
    """Reduce both samples across the chain for each internal coordinate.

    Args:
        data: Sample projections and basis columns in internal coordinate order.

    Returns:
        None. Writes the internal force and JVP with one writer per entry.
    """
    row, column = wp.tid()
    directions = chain.directions_per_state(data)
    state = row // directions
    total, dtotal = wp.float64(0.0), wp.float64(0.0)
    span = data.ranges[column]
    first, count, local = span[0], span[1], span[2]
    for offset in range(count):
        node = first + count - 1 - offset
        for sample in range(2):
            basis = data.basis[node, sample, local]
            if row % directions == 0:
                total += wp.dot(basis, data.projection[state, node, sample])
            dtotal += wp.dot(basis, data.projection_directions[row, node, sample])
    index = column + (3 if data.floating else 0)
    if row % directions == 0:
        data.force[state, index] = total
    data.force_jvp[row, index] = dtotal


def _bind_cells(data, op, device):
    """Pack the shared joint and link layout into planar node arrays.

    Args:
        data: Descriptor receiving the device arrays.
        op: Planar cell operands in segment order.
        device: Target Warp device.

    Returns:
        Number of active nodes, including moving joints.
    """
    segments, cells, width = op.num_segments, op.num_cells, op.max_dof
    internal = op.num_internal_dofs
    joints, links = chain.coordinate_maps(op, planar=True)

    def field(name, shape, *, index=False):
        """Check the shape before broadcasting into a padded node array."""
        values = np.asarray(getattr(op, name))
        if values.shape != shape or (index and values.dtype.kind not in "iu"):
            raise ValueError(f"Expected {name} with shape {shape}")
        return values

    lengths = field("segment_lengths", (segments,))
    widths = field("cell_widths", (segments, cells))
    if not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("Segment lengths must be finite and positive")
    if np.any(widths < 0) or not np.allclose(widths.sum(axis=1), 1.0):
        raise ValueError(
            "Normalized cell_widths must be nonnegative and sum to one per segment"
        )
    masses = np.asarray(op.weighted_inertias, dtype=np.float64)
    if (
        masses.ndim != 3
        or masses.shape[0] != segments
        or not 1 <= masses.shape[1] <= cells
        or masses.shape[2] not in (3, 9)
    ):
        raise ValueError(
            "Expected weighted_inertias with shape (segments, points, 3 or 9)"
        )
    points = masses.shape[1]

    # The joint exponential is exactly the constant sample rule with unit
    # scale. Its twist is already integrated and carries no inertia.
    stride = cells + 1
    distances = np.ones((segments, stride))
    distances[:, 1:] = lengths[:, None] * widths
    reference = np.empty((segments, stride, 2, 3))
    reference[:, 0] = field("joint_reference", (segments, 3))[:, None]
    reference[:, 1:, 0] = field("link_reference_z1", (segments, cells, 3))
    reference[:, 1:, 1] = field("link_reference_z2", (segments, cells, 3))
    basis = np.empty((segments, stride, 2, width, 3))
    basis[:, 0] = field("joint_basis", (segments, 3, width)).transpose(0, 2, 1)[:, None]
    components = None
    if op.link_basis_rows is not None:
        rows = field("link_basis_rows", (segments, width), index=True)
        if ((rows < 0) | (rows >= 3))[links >= 0].any():
            raise ValueError(
                "Active link_basis_rows must index a planar strain component"
            )
        components = rows[:, None, :, None] == np.arange(3)
    for sample, name in enumerate(("link_basis_z1_values", "link_basis_z2_values")):
        if components is None:
            basis[:, 1:, sample] = field(name, (segments, cells, width, 3))
        else:
            values = field(name, (segments, cells, width))
            basis[:, 1:, sample] = values[..., None] * components
    constant = field("link_constant_strain", (segments,)).astype(bool)
    reference[constant, 1:, 1] = reference[constant, 1:, 0]
    basis[constant, 1:, 1] = basis[constant, 1:, 0]

    columns = np.empty((segments, stride, width), dtype=np.int32)
    columns[:, 0] = joints
    columns[:, 1:] = links[:, None]
    # Bind padded columns to a valid index with a zero basis. This keeps
    # the inner sampling loop independent of padding and base type.
    padding = columns < 0
    basis.transpose(0, 1, 3, 2, 4)[padding] = 0.0
    columns += 3 if op.floating else 0
    columns[padding] = 0

    # Pack the active chain once so the device walks consecutive nodes.
    # A zero inertia transports motion through a joint or a massless cell.
    active, items = np.asarray(chain.active_nodes(op, points)).T
    inertias = np.zeros((len(active), masses.shape[-1]))
    inertias[items >= 0] = masses.reshape(-1, masses.shape[-1])[items[items >= 0]]
    # A coordinate reduces just its own joint or link. The final link may
    # omit terminal cells beyond the last inertia in the active sweep.
    ranges = np.empty((internal, 3), dtype=np.int32)
    indices = np.stack((joints, links), axis=1)
    segment, link, local = np.nonzero(indices >= 0)
    counts = np.where(segment == segments - 1, points, cells)
    starts = np.searchsorted(active, segment * stride + link)
    ranges[indices[segment, link, local]] = np.column_stack(
        (starts, np.where(link, counts, 1), local)
    )
    nodes = segments * stride
    data.ranges = wp.array(ranges, dtype=wp.vec3i, device=device)
    data.columns = array(columns.reshape(nodes, width)[active], device)
    data.lengths = array(distances.ravel()[active], device)
    data.reference = wp.array(
        reference.reshape(nodes, 2, 3)[active], dtype=wp.vec3d, device=device
    )
    data.basis = wp.array(
        basis.reshape(nodes, 2, width, 3)[active], dtype=wp.vec3d, device=device
    )
    data.gravity = wp.array(field("gravity", (3,))[None], dtype=wp.vec3d, device=device)
    data.weighted_inertias = array(inertias, device)
    return len(active)


def prepare_inertial_force_and_jvp(
    operands: PlanarCellOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Prepare a planar GVS inertial force and its analytical JVP.

    Args:
        operands: Ordered joints and cells with affine strain samples.
        batch_size: Number of independent states.
        device: Target device for the prepared arrays.
        directions: Consecutive seed rows per state.

    Returns:
        Callable accepting q, v, a, dq, dv, da and a pair of output arrays.
        The plan retains its own workspace for sequential replay.

    Raises:
        ValueError: Invalid dimensions, lengths, device or operand layouts.
    """
    rows = direction_rows(batch_size, directions)
    device = wp.get_device(device)
    nv = operands.num_velocities
    internal = operands.num_internal_dofs
    data = PlanarInertialForceAndJVPData()
    data.floating = operands.floating
    nodes = _bind_cells(data, operands, device)
    chain.allocate_workspace(data, batch_size, rows, nodes, device, planar=True)
    if directions == 1 and device.is_cuda:
        stages = [
            (_single_terms_kernel, (batch_size, nodes)),
            (_single_chain_kernel, batch_size),
        ]
    else:
        stages = [
            (_state_terms_kernel, (batch_size, nodes)),
            (_direction_terms_kernel, (rows, nodes)),
            (_state_chain_kernel, batch_size),
            (_direction_chain_kernel, rows),
        ]
    if internal:
        stages.extend(
            [
                (_projection_kernel, (rows, nodes)),
                (_coordinates_kernel, (rows, internal)),
            ]
        )
    return prepare_launch(data, stages, device, batch_size, rows, nv, nv)
