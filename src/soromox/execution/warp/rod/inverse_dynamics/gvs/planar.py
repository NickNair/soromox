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
    Forces have one row per state and variations have one row per seed.
    """

    floating: bool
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
    values: wp.array2d[wp.float64],
    row: int,
    node: int,
):
    """Apply both sampled strain bases to one coordinate vector.

    Args:
        data: Ordered cell grid with a fixed strain basis.
        values: State inputs or tangent directions.
        row: Input row in values.
        node: Cell index.

    Returns:
        Basis actions at the two Gauss nodes, excluding reference strains.
    """
    offset = 3 if data.floating else 0
    first, second = wp.vec3d(), wp.vec3d()
    for i in range(data.basis.shape[2]):
        x = values[row, offset + i]
        first += data.basis[node, 0, i] * x
        second += data.basis[node, 1, i] * x
    return first, second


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
    xi1, xi2 = _samples(data, data.q, state, node)
    xi1 += data.reference[node, 0]
    xi2 += data.reference[node, 1]
    v1, v2 = _samples(data, data.v, state, node)
    a1, a2 = _samples(data, data.a, state, node)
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
    q1, q2 = _samples(data, data.dq, row, node)
    v1, v2 = _samples(data, data.dv, row, node)
    a1, a2 = _samples(data, data.da, row, node)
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
    for offset in range(data.lengths.shape[0]):
        node = data.lengths.shape[0] - 1 - offset
        for sample in range(2):
            basis = data.basis[node, sample, column]
            if row % directions == 0:
                total += wp.dot(basis, data.projection[state, node, sample])
            dtotal += wp.dot(basis, data.projection_directions[row, node, sample])
    index = column + (3 if data.floating else 0)
    if row % directions == 0:
        data.force[state, index] = total
    data.force_jvp[row, index] = dtotal


def prepare_inertial_force_and_jvp(
    operands: PlanarCellOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Prepare a planar GVS inertial force and its analytical JVP.

    Args:
        operands: Ordered cells with two affine samples and one inertia per cell.
        batch_size: Number of independent states.
        device: Device containing the operand arrays.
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
    base = 3 if operands.floating else 0
    if type(nv) is not int or nv < base:
        raise ValueError("Invalid velocity count for the planar base")
    internal = nv - base
    if not isinstance(operands.lengths, wp.array) or operands.lengths.ndim != 1:
        raise ValueError("Expected a vector of planar cell lengths")
    nodes = operands.lengths.shape[0]
    if nodes < 1:
        raise ValueError("Planar GVS requires at least one cell")
    data = PlanarInertialForceAndJVPData()
    data.floating = operands.floating
    for name, dtype, shapes in (
        ("lengths", wp.float64, ((nodes,),)),
        ("reference", wp.vec3d, ((nodes, 2),)),
        ("basis", wp.vec3d, ((nodes, 2, internal),)),
        ("gravity", wp.vec3d, ((1,),)),
        ("weighted_inertias", wp.float64, ((nodes, 3), (nodes, 9))),
    ):
        values = getattr(operands, name)
        if (
            not isinstance(values, wp.array)
            or values.shape not in shapes
            or values.dtype != dtype
            or values.device != device
        ):
            raise ValueError(
                f"Expected {name} with shape in {shapes} and dtype {dtype} on {device}"
            )
        setattr(data, name, values)
    lengths = operands.lengths.numpy()
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Cell lengths must be finite and positive")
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
