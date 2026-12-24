# ruff: noqa: UP018
"""Analytical inertial force and its JVP for fixed and floating spatial rods.

The kernels evaluate ``I(q, v, a) = M(q) @ a + C(q, v) @ v + G(q)`` for every
state and its derivative ``DI[dq, dv, da]`` along ``D`` directions per state,
for PCS and GVS rods with constant joint bases and affine strain samples. Both
families share the layout of
:class:`~soromox.execution.warp.rod.operands.RodOperands`. PCS links are
constant-strain cells, so they take the same recurrence. Direction rows are
ordered by state, so row ``e * D + d`` belongs to state ``e``.

Everything that depends only on the state is evaluated once per state and
shared by its directions. The launch runs five stages:

1. Gather, per direction row and link coordinate: the padded link values of
   the direction, and of the state on its first direction row.
2. State node terms, per state and node: the transport of each joint and
   cell, its twist and local motion, and the projection columns.
3. Direction node terms, per direction row and node: the variations of the
   twist, the local motion and the projection columns.
4. State chain, per state: body motion from base to tip, then composite
   wrenches from tip to base, projected onto the coordinates.
5. Direction chain, per direction row: the variations of the same sweeps,
   reusing the stored motion and wrenches of the state.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import array
from soromox.execution.warp.common.floating_base import (
    _root_gravity,
    _root_motion,
    _root_rotation,
)
from soromox.execution.warp.common.joints import (
    _joint_basis_column,
    _joint_strain,
    _joint_strain_rate,
)
from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.common.magnus import (
    magnus_hessian_action,
    magnus_jacobian_action,
)
from soromox.execution.warp.common.motion_subspace.se3 import (
    local_motion_directional_derivatives,
    wrench_projection_directional_derivative,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _adjoint_inverse_entry,
    _angular_dot,
    _forward_coefficients,
    _left_action,
    _left_total_derivative_action,
    _translation,
)
from soromox.execution.warp.common.spatial import momentum_wrench
from soromox.execution.warp.common.spatial_inertia import spatial_mass_action
from soromox.execution.warp.rod.cell import (
    _ALPHA,
    _COMMUTATOR,
    _MAGNUS,
    _MAGNUS_DOT,
    _XI1,
    _XI2,
    _XID1,
    _XID2,
    _dynamic_strain_rate,
    _load_sparse_column,
    cell_adjoint_entry,
    evaluate_cell_kinematics,
)
from soromox.execution.warp.rod.operands import FloatingRodOperands, RodOperands

from .common import direction_rows, prepare_launch

wp.set_module_options({"enable_backward": False})

Mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

# Per-node quantities of the state: the twist with its rates, the local motion
# in the proximal frame and the Magnus samples with their rates.
STATE_FIELDS = 12
_OMEGA = wp.constant(0)
_OMEGA_DOT = wp.constant(1)
_OMEGA_DDOT = wp.constant(2)
_VELOCITY = wp.constant(3)
_ACCELERATION = wp.constant(4)
_SAMPLE1 = wp.constant(5)
_SAMPLE2 = wp.constant(6)
_SAMPLE_DOT1 = wp.constant(7)
_SAMPLE_DOT2 = wp.constant(8)
_SAMPLE_DDOT1 = wp.constant(9)
_SAMPLE_DDOT2 = wp.constant(10)
# The Magnus half width and commutator coefficient, in the first two entries.
_SCALARS = wp.constant(11)
# Per-node variations along one direction row.
DIRECTION_FIELDS = 4
_OMEGA_DIRECTION = wp.constant(0)
_POSE_DIRECTION = wp.constant(1)
_VELOCITY_DIRECTION = wp.constant(2)
_ACCELERATION_DIRECTION = wp.constant(3)
# Per-coordinate projection columns of the state: the motion subspace column
# S e = T B e and the twist basis column B e.
COLUMN_FIELDS = 2
_SUBSPACE = wp.constant(0)
_BASIS = wp.constant(1)
# Per-node wrenches of the state. The direction sweeps recompute the cheaper
# body motion in registers rather than loading it.
MOTION_FIELDS = 2
_FORCE = wp.constant(0)
_WRENCH = wp.constant(1)


@wp.struct
class SpatialInertialForceAndJVPData:
    """Inputs, workspace and outputs of the inertial force and JVP kernels.

    Array fields are non-owning views. Dimensions: E = states, D = directions
    per state, S = segments, C = cells per segment, N = velocities,
    W = padded local coordinates and P = S * (C + 1) chain nodes, ordered by
    segment with the joint first.

    Attributes:
        floating: Whether the base uses a quaternion and world velocities.
        root_wrench: Body wrench at the base, shared by all directions.
        joint_q_indices: Joint configuration map, accounting for the quaternion.
        q: Configurations, width N + 1 for a floating base and N otherwise.
        v: Velocities, shape ``(E, N)``.
        a: Accelerations, shape ``(E, N)``.
        dq: Configuration directions with the same width as q.
        dv: Velocity directions, shape ``(E * D, N)``.
        da: Acceleration directions, shape ``(E * D, N)``.
        q_link: Padded link configurations, shape ``(E * S, W)``.
        v_link: Padded link velocities, shape ``(E * S, W)``.
        a_link: Padded link accelerations, shape ``(E * S, W)``.
        dq_link: Padded link configuration directions, shape ``(E * D * S, W)``.
        dv_link: Padded link velocity directions, shape ``(E * D * S, W)``.
        da_link: Padded link acceleration directions, shape ``(E * D * S, W)``.
        joint_basis: Flattened padded joint bases, shape ``(S * 6, W)``.
        joint_reference: Reference joint strains, shape ``(S, 6)``.
        joint_local_to_global: Joint coordinate map, shape ``(S, W)``.
        link_local_to_global: Link coordinate map, shape ``(S, W)``.
        link_basis_rows: Spatial row of every sparse link basis column.
        link_basis_z1: Sparse link basis values at the first Magnus nodes,
            shape ``(S * C, W)``.
        link_basis_z2: Sparse link basis values at the second Magnus nodes.
        link_reference_z1: Reference strains at the first Magnus nodes,
            shape ``(S * C, 6)``.
        link_reference_z2: Reference strains at the second Magnus nodes.
        link_constant_strain: Constant-strain flag of every link.
        segment_lengths: Segment lengths.
        cell_widths: Normalized width of every cell, shape ``(S * C,)``.
        weighted_inertias: Weighted spatial inertias with 6 or 36 entries and
            the same number of massive cells in every segment.
        gravity: Gravity in world axes for a floating base, base axes otherwise.
        num_cells: One-entry array containing C.
        node_adjoint: Inverse adjoint of every node, shape ``(E, P)``.
        node_state: Twist, local motion and Magnus samples, shape
            ``(E, P, STATE_FIELDS)``.
        node_columns: Projection columns, shape ``(E, P, COLUMN_FIELDS, W)``.
        node_motion: Node inertial wrench and composite wrench, shape
            ``(E, P, MOTION_FIELDS)``.
        node_directions: Twist and local motion variations, shape
            ``(E * D, P, DIRECTION_FIELDS)``.
        node_basis_directions: ``T D(B)[dq] e`` per coordinate, shape
            ``(E * D, P, W)``.
        node_force_directions: Node inertial wrench variations, shape
            ``(E * D, P)``.
        force: Output inertial force, shape ``(E, N)``.
        force_jvp: Output inertial force variation, shape ``(E * D, N)``.
    """

    floating: bool
    root_wrench: wp.array[Vec6d]
    joint_q_indices: wp.array2d[wp.int32]
    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    a: wp.array2d[wp.float64]
    dq: wp.array2d[wp.float64]
    dv: wp.array2d[wp.float64]
    da: wp.array2d[wp.float64]
    q_link: wp.array2d[wp.float64]
    v_link: wp.array2d[wp.float64]
    a_link: wp.array2d[wp.float64]
    dq_link: wp.array2d[wp.float64]
    dv_link: wp.array2d[wp.float64]
    da_link: wp.array2d[wp.float64]
    joint_basis: wp.array2d[wp.float64]
    joint_reference: wp.array2d[wp.float64]
    joint_local_to_global: wp.array2d[wp.int32]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_basis_z1: wp.array2d[wp.float64]
    link_basis_z2: wp.array2d[wp.float64]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    link_constant_strain: wp.array[wp.int32]
    segment_lengths: wp.array[wp.float64]
    cell_widths: wp.array[wp.float64]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.float64]
    num_cells: wp.array[wp.int32]
    node_adjoint: wp.array2d[Mat66d]
    node_state: wp.array3d[Vec6d]
    node_columns: wp.array4d[Vec6d]
    node_motion: wp.array3d[Vec6d]
    node_directions: wp.array3d[Vec6d]
    node_basis_directions: wp.array3d[Vec6d]
    node_force_directions: wp.array2d[Vec6d]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]


@wp.func
def _directions(data: SpatialInertialForceAndJVPData) -> int:
    """Directions per state, from the rows of the direction inputs."""
    return data.dq.shape[0] // data.q.shape[0]


@wp.func
def _joint_is_active(data: SpatialInertialForceAndJVPData, segment: int) -> bool:
    """Report whether a joint has coordinates or a nonzero reference strain.

    Args:
        data: Kernel inputs.
        segment: Segment of the joint.

    Returns:
        False for a joint whose transform is the identity at every state.
    """
    for local in range(data.joint_local_to_global.shape[1]):
        if data.joint_local_to_global[segment, local] >= 0:
            return True
    for row in range(6):
        if data.joint_reference[segment, row] != wp.float64(0.0):
            return True
    return False


@wp.func
def _mass_points(data: SpatialInertialForceAndJVPData) -> int:
    """Massive cells per segment, from the rows of the weighted inertias."""
    return data.weighted_inertias.shape[0] // data.segment_lengths.shape[0]


@wp.func
def _node_is_active(data: SpatialInertialForceAndJVPData, node: int) -> bool:
    """Report whether the chain sweep visits a node.

    Args:
        data: Kernel inputs.
        node: Chain node.

    Returns:
        False for identity joints and for a massless final cell, which has no
        successor, so its composite wrench vanishes.
    """
    cells = data.num_cells[0]
    segment = node // (cells + 1)
    cell = node % (cells + 1) - 1
    if cell < 0:
        return _joint_is_active(data, segment)
    nodes = data.segment_lengths.shape[0] * (cells + 1)
    return not (node == nodes - 1 and cell >= _mass_points(data))


@wp.func
def _node_coordinate(
    data: SpatialInertialForceAndJVPData, segment: int, cell: int, local: int
) -> int:
    """Global velocity index of a node's local coordinate, or -1 for padding."""
    if cell < 0:
        return data.joint_local_to_global[segment, local]
    return data.link_local_to_global[segment, local]


@wp.func
def inertial_gather_at(data: SpatialInertialForceAndJVPData, row: int, index: int):
    """Gather one padded link coordinate of a direction row and its state.

    Args:
        data: Kernel inputs and workspace.
        row: Direction row.
        index: Flattened segment and link-local coordinate index.

    Returns:
        None. Writes the direction ``*_link`` rows, and the state rows on the
        first direction of each state. Padding is zero.
    """
    width = data.link_local_to_global.shape[1]
    segments = data.segment_lengths.shape[0]
    segment, local = index // width, index % width
    column = data.link_local_to_global[segment, local]
    q_column = column + int(data.floating)
    zero = wp.float64(0.0)
    link = row * segments + segment
    data.dq_link[link, local] = zero
    data.dv_link[link, local] = zero
    data.da_link[link, local] = zero
    if column >= 0:
        data.dq_link[link, local] = data.dq[row, q_column]
        data.dv_link[link, local] = data.dv[row, column]
        data.da_link[link, local] = data.da[row, column]
    directions = _directions(data)
    if row % directions != 0:
        return
    state = row // directions
    link = state * segments + segment
    data.q_link[link, local] = zero
    data.v_link[link, local] = zero
    data.a_link[link, local] = zero
    if column >= 0:
        data.q_link[link, local] = data.q[state, q_column]
        data.v_link[link, local] = data.v[state, column]
        data.a_link[link, local] = data.a[state, column]


@wp.func
def _cell_rates(
    data: SpatialInertialForceAndJVPData,
    values: wp.array2d[wp.float64],
    segment: int,
    cell: int,
    row: int,
):
    """Apply the link basis at both Magnus nodes of a cell to link values.

    Args:
        data: Kernel inputs.
        values: Padded link values, shape ``(E * S, D)``.
        segment: Segment of the cell.
        cell: Cell index within the segment.
        row: Flattened world and segment row of ``values``.

    Returns:
        Tuple of the strain actions at the first and second Magnus nodes. A
        constant-strain link samples the first node twice.
    """
    item = segment * data.num_cells[0] + cell
    rows = data.link_basis_rows
    first = _dynamic_strain_rate(data.link_basis_z1, rows, values, item, segment, row)
    second = first
    if data.link_constant_strain[segment] == 0:
        second = _dynamic_strain_rate(
            data.link_basis_z2, rows, values, item, segment, row
        )
    return first, second


@wp.func
def _cell_columns(
    data: SpatialInertialForceAndJVPData, segment: int, cell: int, local: int
):
    """Load one strain basis column at both Magnus nodes of a cell.

    Args:
        data: Kernel inputs.
        segment: Segment of the cell.
        cell: Cell index within the segment.
        local: Link-local coordinate.

    Returns:
        Tuple ``(first, second)`` of basis columns. A constant-strain link
        samples the first node twice.
    """
    item = segment * data.num_cells[0] + cell
    first = _load_sparse_column(
        data.link_basis_z1, data.link_basis_rows, item, segment, local
    )
    second = first
    if data.link_constant_strain[segment] == 0:
        second = _load_sparse_column(
            data.link_basis_z2, data.link_basis_rows, item, segment, local
        )
    return first, second


@wp.func
def _inverse_adjoint(omega: Vec6d) -> Mat66d:
    """Inverse adjoint of ``exp(omega)`` for a joint twist.

    Args:
        omega: Integrated twist.

    Returns:
        Transport from the proximal frame to the node frame.
    """
    rotation = wp.vec3d(omega[0], omega[1], omega[2])
    angle_sq = wp.dot(rotation, rotation)
    coefficients = _forward_coefficients(angle_sq)
    translation = _translation(
        rotation, wp.vec3d(omega[3], omega[4], omega[5]), coefficients
    )
    result = Mat66d()
    for row in range(6):
        for column in range(6):
            result[row, column] = _adjoint_inverse_entry(
                rotation, translation, angle_sq, coefficients, row, column
            )
    return result


@wp.func
def inertial_state_terms_at(
    data: SpatialInertialForceAndJVPData, state: int, node: int
):
    """Prepare the transport, twist, local motion and columns of one node.

    For a Magnus cell with strain samples ``xi`` affine in the coordinates,
    ``omega_dot = J(xi_dot)`` and ``omega_ddot = J(xi_ddot) + H(xi_dot, xi_dot)``,
    with ``J`` and ``H`` the Magnus Jacobian and Hessian actions. A joint is
    linear, so its terms are basis actions.

    Args:
        data: Kernel inputs and workspace.
        state: State index.
        node: Chain node.

    Returns:
        None. Writes ``node_adjoint``, ``node_state`` and ``node_columns`` of
        active nodes.
    """
    if not _node_is_active(data, node):
        return
    cells = data.num_cells[0]
    segment = node // (cells + 1)
    cell = node % (cells + 1) - 1
    omega = Vec6d()
    omega_dot = Vec6d()
    omega_ddot = Vec6d()
    xi1 = Vec6d()
    xi2 = Vec6d()
    xi_dot1 = Vec6d()
    xi_dot2 = Vec6d()
    xi_ddot1 = Vec6d()
    xi_ddot2 = Vec6d()
    alpha = wp.float64(0.0)
    coefficient = wp.float64(0.0)
    adjoint = Mat66d()
    if cell < 0:
        joints = data.joint_local_to_global
        joint_basis = data.joint_basis
        omega = _joint_strain(
            joint_basis,
            data.joint_reference,
            data.q,
            data.joint_q_indices,
            state,
            segment,
        )
        omega_dot = _joint_strain_rate(joint_basis, data.v, joints, state, segment)
        omega_ddot = _joint_strain_rate(joint_basis, data.a, joints, state, segment)
        adjoint = _inverse_adjoint(omega)
    else:
        item = segment * cells + cell
        row = state * data.segment_lengths.shape[0] + segment
        kinematics = evaluate_cell_kinematics(
            data.q_link,
            data.v_link,
            data.link_basis_z1,
            data.link_basis_z2,
            data.link_basis_rows,
            data.link_reference_z1,
            data.link_reference_z2,
            data.segment_lengths,
            data.cell_widths,
            data.link_constant_strain[segment],
            item,
            segment,
            row,
        )
        xi1, xi2 = kinematics[_XI1], kinematics[_XI2]
        xi_dot1, xi_dot2 = kinematics[_XID1], kinematics[_XID2]
        alpha, coefficient = kinematics[_ALPHA, 0], kinematics[_COMMUTATOR, 0]
        omega, omega_dot = kinematics[_MAGNUS], kinematics[_MAGNUS_DOT]
        xi_ddot1, xi_ddot2 = _cell_rates(data, data.a_link, segment, cell, row)
        for i in range(6):
            for j in range(6):
                adjoint[i, j] = cell_adjoint_entry(kinematics, i, j)
        omega_ddot = magnus_jacobian_action(
            xi1, xi2, xi_ddot1, xi_ddot2, alpha, coefficient
        ) + magnus_hessian_action(xi_dot1, xi_dot2, xi_dot1, xi_dot2, coefficient)

    angle_sq = _angular_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(angle_sq)
    c_rate = (
        wp.float64(2.0)
        * _angular_dot(omega, omega_dot)
        * spatial_left_jacobian_derivatives(angle_sq)
    )
    data.node_adjoint[state, node] = adjoint
    data.node_state[state, node, _OMEGA] = omega
    data.node_state[state, node, _OMEGA_DOT] = omega_dot
    data.node_state[state, node, _OMEGA_DDOT] = omega_ddot
    data.node_state[state, node, _VELOCITY] = _left_action(omega, omega_dot, c)
    data.node_state[state, node, _ACCELERATION] = _left_action(
        omega, omega_ddot, c
    ) + _left_total_derivative_action(omega, omega_dot, omega_dot, Vec6d(), c, c_rate)
    data.node_state[state, node, _SAMPLE1] = xi1
    data.node_state[state, node, _SAMPLE2] = xi2
    data.node_state[state, node, _SAMPLE_DOT1] = xi_dot1
    data.node_state[state, node, _SAMPLE_DOT2] = xi_dot2
    data.node_state[state, node, _SAMPLE_DDOT1] = xi_ddot1
    data.node_state[state, node, _SAMPLE_DDOT2] = xi_ddot2
    scalars = Vec6d()
    scalars[0] = alpha
    scalars[1] = coefficient
    data.node_state[state, node, _SCALARS] = scalars

    for local in range(data.link_local_to_global.shape[1]):
        if _node_coordinate(data, segment, cell, local) >= 0:
            # Twist basis column B e. A joint basis is constant.
            basis = Vec6d()
            if cell < 0:
                basis = _joint_basis_column(data.joint_basis, segment, local)
            else:
                b1, b2 = _cell_columns(data, segment, cell, local)
                basis = magnus_jacobian_action(xi1, xi2, b1, b2, alpha, coefficient)
            data.node_columns[state, node, _SUBSPACE, local] = _left_action(
                omega, basis, c
            )
            data.node_columns[state, node, _BASIS, local] = basis


@wp.func
def inertial_direction_terms_at(
    data: SpatialInertialForceAndJVPData, row: int, node: int
):
    """Vary the twist, local motion and columns of one node along a direction.

    With ``dxi``, ``dxi_dot`` and ``dxi_ddot`` the strain actions of ``dq``,
    ``dv`` and ``da`` for a Magnus cell,

    - ``d(omega) = J(dxi)``, ``d(omega_dot) = J(dxi_dot) + H(xi_dot, dxi)``,
    - ``d(omega_ddot) = J(dxi_ddot) + H(xi_ddot, dxi) + 2 H(xi_dot, dxi_dot)``.

    The variations then pass through ``local_motion_directional_derivatives``.

    Args:
        data: Kernel inputs, stored state terms and workspace.
        row: Direction row.
        node: Chain node.

    Returns:
        None. Writes ``node_directions`` and ``node_basis_directions`` of
        active nodes.
    """
    if not _node_is_active(data, node):
        return
    cells = data.num_cells[0]
    segment = node // (cells + 1)
    cell = node % (cells + 1) - 1
    state = row // _directions(data)
    omega = data.node_state[state, node, _OMEGA]
    omega_direction = Vec6d()
    omega_dot_direction = Vec6d()
    omega_ddot_direction = Vec6d()
    xi1 = data.node_state[state, node, _SAMPLE1]
    xi2 = data.node_state[state, node, _SAMPLE2]
    coefficient = data.node_state[state, node, _SCALARS][1]
    dxi1 = Vec6d()
    dxi2 = Vec6d()
    if cell < 0:
        joints = data.joint_local_to_global
        joint_basis = data.joint_basis
        omega_direction = _joint_strain_rate(
            joint_basis, data.dq, data.joint_q_indices, row, segment
        )
        omega_dot_direction = _joint_strain_rate(
            joint_basis, data.dv, joints, row, segment
        )
        omega_ddot_direction = _joint_strain_rate(
            joint_basis, data.da, joints, row, segment
        )
    else:
        link = row * data.segment_lengths.shape[0] + segment
        alpha = data.node_state[state, node, _SCALARS][0]
        xi_dot1 = data.node_state[state, node, _SAMPLE_DOT1]
        xi_dot2 = data.node_state[state, node, _SAMPLE_DOT2]
        xi_ddot1 = data.node_state[state, node, _SAMPLE_DDOT1]
        xi_ddot2 = data.node_state[state, node, _SAMPLE_DDOT2]
        dxi1, dxi2 = _cell_rates(data, data.dq_link, segment, cell, link)
        dxi_dot1, dxi_dot2 = _cell_rates(data, data.dv_link, segment, cell, link)
        dxi_ddot1, dxi_ddot2 = _cell_rates(data, data.da_link, segment, cell, link)
        omega_direction = magnus_jacobian_action(
            xi1, xi2, dxi1, dxi2, alpha, coefficient
        )
        omega_dot_direction = magnus_jacobian_action(
            xi1, xi2, dxi_dot1, dxi_dot2, alpha, coefficient
        ) + magnus_hessian_action(xi_dot1, xi_dot2, dxi1, dxi2, coefficient)
        omega_ddot_direction = (
            magnus_jacobian_action(xi1, xi2, dxi_ddot1, dxi_ddot2, alpha, coefficient)
            + magnus_hessian_action(xi_ddot1, xi_ddot2, dxi1, dxi2, coefficient)
            + wp.float64(2.0)
            * magnus_hessian_action(xi_dot1, xi_dot2, dxi_dot1, dxi_dot2, coefficient)
        )

    pose_direction, velocity_direction, acceleration_direction = (
        local_motion_directional_derivatives(
            omega,
            data.node_state[state, node, _OMEGA_DOT],
            data.node_state[state, node, _OMEGA_DDOT],
            omega_direction,
            omega_dot_direction,
            omega_ddot_direction,
        )
    )
    data.node_directions[row, node, _OMEGA_DIRECTION] = omega_direction
    data.node_directions[row, node, _POSE_DIRECTION] = pose_direction
    data.node_directions[row, node, _VELOCITY_DIRECTION] = velocity_direction
    data.node_directions[row, node, _ACCELERATION_DIRECTION] = acceleration_direction

    if cell < 0:
        # A joint basis is constant, so D(B)[dq] vanishes.
        return
    c = spatial_left_jacobian_coefficients(_angular_dot(omega, omega))
    for local in range(data.link_local_to_global.shape[1]):
        if _node_coordinate(data, segment, cell, local) >= 0:
            b1, b2 = _cell_columns(data, segment, cell, local)
            data.node_basis_directions[row, node, local] = _left_action(
                omega, magnus_hessian_action(b1, b2, dxi1, dxi2, coefficient), c
            )


@wp.func
def _node_mass(data: SpatialInertialForceAndJVPData, segment: int, cell: int) -> int:
    """Row of a node's weighted inertia, or -1 for joints and massless cells."""
    points = _mass_points(data)
    if cell < 0 or cell >= points:
        return -1
    return segment * points + cell


@wp.func
def _rotate(rotation: wp.mat33d, x: Vec6d):
    """Change the axes of the angular and linear parts at a common origin."""
    angular = rotation * wp.vec3d(x[0], x[1], x[2])
    linear = rotation * wp.vec3d(x[3], x[4], x[5])
    return Vec6d(angular[0], angular[1], angular[2], linear[0], linear[1], linear[2])


@wp.func
def _base_vector(x: wp.array2d[wp.float64], row: int):
    """Load a world velocity, acceleration or variation."""
    return Vec6d(x[row, 0], x[row, 1], x[row, 2], x[row, 3], x[row, 4], x[row, 5])


@wp.func
def _rotation_direction(data: SpatialInertialForceAndJVPData, state: int, row: int):
    """Body angular variation of a normalized scalar-last quaternion.

    The imaginary part of 2 * inverse(q) * dq includes the derivative
    of normalization. At zero use the rotation helper's identity fallback.
    """
    q, dq = data.q, data.dq
    xyz = wp.vec3d(q[state, 0], q[state, 1], q[state, 2])
    w = q[state, 3]
    norm_sq = wp.dot(xyz, xyz) + w * w
    result = Vec6d()
    if norm_sq > wp.float64(0.0):
        dxyz = wp.vec3d(dq[row, 0], dq[row, 1], dq[row, 2])
        angle = (wp.float64(2.0) / norm_sq) * (
            w * dxyz - dq[row, 3] * xyz - wp.cross(xyz, dxyz)
        )
        for k in range(3):
            result[k] = angle[k]
    return result


@wp.func
def _root_state(data: SpatialInertialForceAndJVPData, state: int, rotation: wp.mat33d):
    """Combine world acceleration and gravity before adding the rotating-frame bias."""
    velocity, bias = _root_motion(rotation, data.v, state)
    acceleration = _rotate(rotation, _base_vector(data.a, state)) - _root_gravity(
        rotation, data.gravity
    )
    return velocity, acceleration, bias


@wp.func
def inertial_state_chain_at(
    data: SpatialInertialForceAndJVPData, state: int, unused: int
):
    """Sweep the chain of one state and project its inertial force.

    From base to tip, with node transport ``X`` and local motion ``r`` and
    ``rho``, ``eta = X (eta_parent + r)`` and
    ``eta_dot = X (eta_dot_parent + rho + [eta_parent, r])``. The node force is
    ``F = M eta_dot - ad(eta).T M eta``. From tip to base,
    ``W = X.T (W_child + F)``, and each coordinate receives ``(S e).T W``.

    Args:
        data: Kernel inputs and workspace.
        state: State index.
        unused: Index of the single lane per state.

    Returns:
        None. Writes ``node_motion`` of active nodes and ``force``.
    """
    cells = data.num_cells[0]
    nodes = data.segment_lengths.shape[0] * (cells + 1)
    velocity = Vec6d()
    acceleration = Vec6d()
    rotation = wp.mat33d()
    if data.floating:
        rotation = _root_rotation(data.q, state)
        velocity, rotated, bias = _root_state(data, state, rotation)
        acceleration = rotated + bias
    else:
        for row in range(6):
            acceleration[row] = -data.gravity[row]
    for node in range(nodes):
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            adjoint = data.node_adjoint[state, node]
            r = data.node_state[state, node, _VELOCITY]
            rho = data.node_state[state, node, _ACCELERATION]
            acceleration = adjoint * (acceleration + rho + _ad_action(velocity, r))
            velocity = adjoint * (velocity + r)
            force = Vec6d()
            item = _node_mass(data, segment, cell)
            if item >= 0:
                masses = data.weighted_inertias
                force = spatial_mass_action(
                    masses, item, acceleration
                ) + momentum_wrench(
                    velocity, spatial_mass_action(masses, item, velocity)
                )
            data.node_motion[state, node, _FORCE] = force

    for row in range(data.force.shape[1]):
        data.force[state, row] = wp.float64(0.0)
    wrench = Vec6d()
    node = nodes - 1
    while node >= 0:
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            transpose = wp.transpose(data.node_adjoint[state, node])
            wrench = transpose * (wrench + data.node_motion[state, node, _FORCE])
            data.node_motion[state, node, _WRENCH] = wrench
            for local in range(data.link_local_to_global.shape[1]):
                index = _node_coordinate(data, segment, cell, local)
                if index >= 0:
                    data.force[state, index] += wp.dot(
                        data.node_columns[state, node, _SUBSPACE, local], wrench
                    )
        node -= 1
    if data.floating:
        data.root_wrench[state] = wrench
        world = _rotate(wp.transpose(rotation), wrench)
        for k in range(6):
            data.force[state, k] = world[k]


@wp.func
def inertial_direction_chain_at(
    data: SpatialInertialForceAndJVPData, row: int, unused: int
):
    """Sweep the chain variations of one direction row and project them.

    The forward sweep of the state is repeated in registers, which is cheaper
    than loading it. With pose variation ``p = T @ d(omega)``,

    - ``d(eta) = X (d(eta_parent) + d(r) - [p, eta_parent + r])``,
    - ``d(eta_dot) = X (d(eta_dot_parent) + d(rho) + [d(eta_parent), r]
      + [eta_parent, d(r)] - [p, eta_dot_parent + rho + [eta_parent, r]])``,

    because ``d(X) = -X ad(p)``. The node force varies as
    ``d(F) = M d(eta_dot) - ad(d(eta)).T M eta - ad(eta).T M d(eta)``. From tip
    to base, ``d(W) = X.T (d(W_child) + d(F)) - ad(p).T W``. With ``S = T B``,
    ``d((S e).T W) = (S e).T d(W) + (B e).T d(T.T) W + (D(B)[dq] e).T T.T W``.

    Args:
        data: Kernel inputs, stored state wrenches and workspace.
        row: Direction row.
        unused: Index of the single lane per direction row.

    Returns:
        None. Writes ``node_force_directions`` of active nodes and
        ``force_jvp``.
    """
    cells = data.num_cells[0]
    nodes = data.segment_lengths.shape[0] * (cells + 1)
    state = row // _directions(data)
    velocity = Vec6d()
    acceleration = Vec6d()
    velocity_direction = Vec6d()
    acceleration_direction = Vec6d()
    rotation = wp.mat33d()
    angle = Vec6d()
    if data.floating:
        rotation = _root_rotation(data.q, state)
        angle = _rotation_direction(data, state, row)
        velocity, rotated, bias = _root_state(data, state, rotation)
        acceleration = rotated + bias
        velocity_direction = _rotate(rotation, _base_vector(data.dv, row)) - _ad_action(
            angle, velocity
        )
        acceleration_direction = _rotate(
            rotation, _base_vector(data.da, row)
        ) - _ad_action(angle, rotated)
        # Differentiate -omega x u in the moving base frame.
        omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
        linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
        dw = wp.vec3d(
            velocity_direction[0], velocity_direction[1], velocity_direction[2]
        )
        du = wp.vec3d(
            velocity_direction[3], velocity_direction[4], velocity_direction[5]
        )
        dbias = wp.cross(linear, dw) - wp.cross(omega, du)
        for k in range(3):
            acceleration_direction[k + 3] += dbias[k]
    else:
        for index in range(6):
            acceleration[index] = -data.gravity[index]
    for node in range(nodes):
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            adjoint = data.node_adjoint[state, node]
            r = data.node_state[state, node, _VELOCITY]
            rho = data.node_state[state, node, _ACCELERATION]
            p = data.node_directions[row, node, _POSE_DIRECTION]
            dr = data.node_directions[row, node, _VELOCITY_DIRECTION]
            entry_velocity = velocity + r
            entry_acceleration = acceleration + rho + _ad_action(velocity, r)
            entry_velocity_direction = (
                velocity_direction + dr - _ad_action(p, entry_velocity)
            )
            entry_acceleration_direction = (
                acceleration_direction
                + data.node_directions[row, node, _ACCELERATION_DIRECTION]
                + _ad_action(velocity_direction, r)
                + _ad_action(velocity, dr)
                - _ad_action(p, entry_acceleration)
            )
            velocity = adjoint * entry_velocity
            acceleration = adjoint * entry_acceleration
            velocity_direction = adjoint * entry_velocity_direction
            acceleration_direction = adjoint * entry_acceleration_direction
            force_direction = Vec6d()
            item = _node_mass(data, segment, cell)
            if item >= 0:
                masses = data.weighted_inertias
                force_direction = (
                    spatial_mass_action(masses, item, acceleration_direction)
                    + momentum_wrench(
                        velocity_direction, spatial_mass_action(masses, item, velocity)
                    )
                    + momentum_wrench(
                        velocity, spatial_mass_action(masses, item, velocity_direction)
                    )
                )
            data.node_force_directions[row, node] = force_direction

    for column in range(data.force_jvp.shape[1]):
        data.force_jvp[row, column] = wp.float64(0.0)
    wrench_direction = Vec6d()
    node = nodes - 1
    while node >= 0:
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            wrench = data.node_motion[state, node, _WRENCH]
            # momentum_wrench(p, W) = -ad(p).T W.
            wrench_direction = wp.transpose(data.node_adjoint[state, node]) * (
                wrench_direction + data.node_force_directions[row, node]
            ) + momentum_wrench(
                data.node_directions[row, node, _POSE_DIRECTION], wrench
            )
            # d(T.T) W along d(omega), with W held fixed.
            moved = wrench_projection_directional_derivative(
                data.node_state[state, node, _OMEGA],
                wrench,
                data.node_directions[row, node, _OMEGA_DIRECTION],
            )
            for local in range(data.link_local_to_global.shape[1]):
                index = _node_coordinate(data, segment, cell, local)
                if index >= 0:
                    variation = wp.dot(
                        data.node_columns[state, node, _SUBSPACE, local],
                        wrench_direction,
                    ) + wp.dot(data.node_columns[state, node, _BASIS, local], moved)
                    if cell >= 0:
                        variation += wp.dot(
                            data.node_basis_directions[row, node, local], wrench
                        )
                    data.force_jvp[row, index] += variation
        node -= 1
    if data.floating:
        # Both the accumulated wrench and its world axes vary.
        world = _rotate(
            wp.transpose(rotation),
            wrench_direction + _ad_action(angle, data.root_wrench[state]),
        )
        for k in range(6):
            data.force_jvp[row, k] = world[k]


@wp.kernel(enable_backward=False)
def homogeneous_inertial_gather_kernel(data: SpatialInertialForceAndJVPData):
    """Launch over ``(E * D, S * W)``: stage 1, the padded link values."""
    row, index = wp.tid()
    inertial_gather_at(data, row, index)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_state_terms_kernel(data: SpatialInertialForceAndJVPData):
    """Launch over ``(E, P)``: stage 2, the node terms of each state."""
    state, node = wp.tid()
    inertial_state_terms_at(data, state, node)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_direction_terms_kernel(data: SpatialInertialForceAndJVPData):
    """Launch over ``(E * D, P)``: stage 3, the node variations."""
    row, node = wp.tid()
    inertial_direction_terms_at(data, row, node)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_state_chain_kernel(data: SpatialInertialForceAndJVPData):
    """Launch over ``(E, 1)``: stage 4, the chain sweep of each state."""
    state, unused = wp.tid()
    inertial_state_chain_at(data, state, unused)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_direction_chain_kernel(data: SpatialInertialForceAndJVPData):
    """Launch over ``(E * D, 1)``: stage 5, the chain variations."""
    row, unused = wp.tid()
    inertial_direction_chain_at(data, row, unused)


def prepare_inertial_force_and_jvp(
    operands: RodOperands | FloatingRodOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Bind spatial rod operands and allocate the inertial JVP workspace.

    Args:
        operands: Spatial PCS or GVS rod operands with a fixed strain basis.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Directions per state.

    Returns:
        Launch taking q, v, a, dq, dv, da and a pair of disjoint outputs.
        A floating base adds seven configuration and six velocity columns.
    """
    if getattr(operands, "strain_parameterization", None) is not None:
        raise NotImplementedError(
            "The analytical inertial force JVP requires a fixed strain basis"
        )
    rows = direction_rows(batch_size, directions)
    device = wp.get_device(device)
    floating = isinstance(operands, FloatingRodOperands)
    nv = int(operands.num_velocities if floating else operands.num_dofs)
    nq = nv + int(floating)
    segments = int(operands.num_segments)
    cells = int(operands.num_cells)
    width = int(operands.max_dof)
    items = segments * cells
    nodes = segments * (cells + 1)
    data = SpatialInertialForceAndJVPData()
    data.floating = floating
    if floating:
        data.root_wrench = wp.empty(batch_size, dtype=Vec6d, device=device)

    # Keep padding at -1. Coordinate and velocity offsets differ by one
    # because the base quaternion has four stored components.
    def indices(mapping, offset):
        values = np.asarray(mapping)
        return array(np.where(values < 0, -1, values + offset), device)

    data.joint_local_to_global = indices(
        operands.joint_local_to_global, 6 if floating else 0
    )
    data.joint_q_indices = (
        indices(operands.joint_local_to_global, 7)
        if floating
        else data.joint_local_to_global
    )
    data.link_local_to_global = indices(
        operands.link_local_to_global, 6 if floating else 0
    )
    data.joint_basis = array(
        np.reshape(operands.joint_basis, (segments * 6, width)), device
    )
    data.joint_reference = array(
        np.reshape(operands.joint_reference, (segments, 6)), device
    )
    data.link_basis_rows = array(operands.link_basis_rows, device)
    data.link_basis_z1 = array(
        np.reshape(operands.link_basis_z1_values, (items, width)), device
    )
    data.link_basis_z2 = array(
        np.reshape(operands.link_basis_z2_values, (items, width)), device
    )
    data.link_reference_z1 = array(
        np.reshape(operands.link_reference_z1, (items, 6)), device
    )
    data.link_reference_z2 = array(
        np.reshape(operands.link_reference_z2, (items, 6)), device
    )
    data.segment_lengths = array(operands.segment_lengths, device)
    data.cell_widths = array(np.reshape(operands.cell_widths, (items,)), device)
    masses = np.asarray(operands.weighted_inertias)
    data.weighted_inertias = array(masses.reshape(-1, masses.shape[-1]), device)
    data.gravity = array(
        operands.gravity_world if floating else operands.gravity_base, device
    )
    data.num_cells = array([cells], device)
    data.link_constant_strain = array(operands.link_constant_strain, device)

    for name in ("q", "v", "a"):
        setattr(
            data,
            name + "_link",
            wp.empty((batch_size * segments, width), dtype=wp.float64, device=device),
        )
        setattr(
            data,
            "d" + name + "_link",
            wp.empty((rows * segments, width), dtype=wp.float64, device=device),
        )
    data.node_adjoint = wp.empty((batch_size, nodes), dtype=Mat66d, device=device)
    data.node_state = wp.empty(
        (batch_size, nodes, STATE_FIELDS), dtype=Vec6d, device=device
    )
    data.node_columns = wp.empty(
        (batch_size, nodes, COLUMN_FIELDS, width), dtype=Vec6d, device=device
    )
    data.node_motion = wp.empty(
        (batch_size, nodes, MOTION_FIELDS), dtype=Vec6d, device=device
    )
    data.node_directions = wp.empty(
        (rows, nodes, DIRECTION_FIELDS), dtype=Vec6d, device=device
    )
    data.node_basis_directions = wp.empty(
        (rows, nodes, width), dtype=Vec6d, device=device
    )
    data.node_force_directions = wp.empty((rows, nodes), dtype=Vec6d, device=device)
    stages = (
        (homogeneous_inertial_gather_kernel, (rows, data.link_local_to_global.size)),
        (homogeneous_inertial_state_terms_kernel, (batch_size, nodes)),
        (homogeneous_inertial_direction_terms_kernel, (rows, nodes)),
        (homogeneous_inertial_state_chain_kernel, (batch_size, 1)),
        (homogeneous_inertial_direction_chain_kernel, (rows, 1)),
    )
    return prepare_launch(data, stages, device, batch_size, rows, nq, nv)


__all__ = [
    "SpatialInertialForceAndJVPData",
    "homogeneous_inertial_direction_chain_kernel",
    "homogeneous_inertial_direction_terms_kernel",
    "homogeneous_inertial_gather_kernel",
    "homogeneous_inertial_state_chain_kernel",
    "homogeneous_inertial_state_terms_kernel",
    "inertial_direction_chain_at",
    "inertial_direction_terms_at",
    "inertial_gather_at",
    "inertial_state_chain_at",
    "inertial_state_terms_at",
    "prepare_inertial_force_and_jvp",
]
