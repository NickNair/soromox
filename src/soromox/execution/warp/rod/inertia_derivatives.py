# ruff: noqa: UP018
"""Analytical inertial force and its JVP for fixed-base spatial rods.

The kernels evaluate ``I(q, v, a) = M(q) @ a + C(q, v) @ v + G(q)`` and its
derivative ``DI[dq, dv, da]`` along one direction per world, for PCS and GVS
rods with constant joint bases and affine strain samples. Both families share
the layout of :class:`~soromox.execution.warp.rod.operands.RodOperands`. PCS
links are constant-strain cells, so they take the same recurrence.

The launch runs three stages:

1. Gather, per world and link coordinate: the padded link values of the state
   and direction.
2. Node terms, per world and node: the transport of each joint and cell, its
   local motion, and the variations of the local motion along the direction.
3. Chain, per world: body motion and its variation from base to tip, then
   composite wrenches and their variations from tip to base, projected onto
   the coordinates.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import array, workspace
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
from soromox.execution.warp.rod.operands import RodOperands

wp.set_module_options({"enable_backward": False})

Mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

# Per-node twist and local motion in the proximal frame, with their variations.
NODE_FIELDS = 7
_OMEGA = wp.constant(0)
_OMEGA_DIRECTION = wp.constant(1)
_VELOCITY = wp.constant(2)
_ACCELERATION = wp.constant(3)
_POSE_DIRECTION = wp.constant(4)
_VELOCITY_DIRECTION = wp.constant(5)
_ACCELERATION_DIRECTION = wp.constant(6)
# Per-coordinate projection columns: the motion subspace column S e = T B e,
# the twist basis column B e and T D(B)[dq] e.
COLUMN_FIELDS = 3
_SUBSPACE = wp.constant(0)
_BASIS = wp.constant(1)
_BASIS_DIRECTION = wp.constant(2)


@wp.struct
class InertialForceAndJVPData:
    """Inputs, workspace and outputs of the inertial force and JVP kernels.

    Array fields are non-owning views. Dimensions: E = worlds, S = segments,
    C = cells per segment, N = velocities, D = padded local coordinates and
    P = S * (C + 1) chain nodes, ordered by segment with the joint first.

    Attributes:
        q_internal: Configurations, shape ``(E, N)``.
        v_internal: Velocities, shape ``(E, N)``.
        a_internal: Accelerations, shape ``(E, N)``.
        dq: Configuration directions, shape ``(E, N)``.
        dv: Velocity directions, shape ``(E, N)``.
        da: Acceleration directions, shape ``(E, N)``.
        q_link: Padded link configurations, shape ``(E * S, D)``.
        v_link: Padded link velocities, shape ``(E * S, D)``.
        a_link: Padded link accelerations, shape ``(E * S, D)``.
        dq_link: Padded link configuration directions, shape ``(E * S, D)``.
        dv_link: Padded link velocity directions, shape ``(E * S, D)``.
        da_link: Padded link acceleration directions, shape ``(E * S, D)``.
        joint_basis: Flattened padded joint bases, shape ``(S * 6, D)``.
        joint_reference: Reference joint strains, shape ``(S, 6)``.
        joint_local_to_global: Joint coordinate map, shape ``(S, D)``.
        link_local_to_global: Link coordinate map, shape ``(S, D)``.
        link_basis_rows: Spatial row of every sparse link basis column.
        link_basis_z1: Sparse link basis values at the first Magnus nodes,
            shape ``(S * C, D)``.
        link_basis_z2: Sparse link basis values at the second Magnus nodes.
        link_reference_z1: Reference strains at the first Magnus nodes,
            shape ``(S * C, 6)``.
        link_reference_z2: Reference strains at the second Magnus nodes.
        link_constant_strain: Constant-strain flag of every link.
        segment_lengths: Segment lengths.
        cell_widths: Normalized width of every cell, shape ``(S * C,)``.
        weighted_inertias: Weighted spatial inertias with 6 or 36 entries and
            the same number of massive cells in every segment.
        gravity_base: Spatial gravity acceleration in the base frame.
        num_cells: One-entry array containing C.
        node_adjoint: Inverse adjoint of every node, shape ``(E, P)``.
        node_terms: Twist and local motion terms, shape ``(E, P, NODE_FIELDS)``.
        node_columns: Projection columns, shape ``(E, P, COLUMN_FIELDS, D)``.
        node_forces: Node inertial wrench and its variation, shape
            ``(E, P, 2)``.
        force: Output inertial force, shape ``(E, N)``.
        force_jvp: Output inertial force variation, shape ``(E, N)``.
    """

    q_internal: wp.array2d[wp.float64]
    v_internal: wp.array2d[wp.float64]
    a_internal: wp.array2d[wp.float64]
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
    gravity_base: wp.array[wp.float64]
    num_cells: wp.array[wp.int32]
    node_adjoint: wp.array2d[Mat66d]
    node_terms: wp.array3d[Vec6d]
    node_columns: wp.array4d[Vec6d]
    node_forces: wp.array3d[Vec6d]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]


@wp.func
def _joint_is_active(data: InertialForceAndJVPData, segment: int) -> bool:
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
def _mass_points(data: InertialForceAndJVPData) -> int:
    """Massive cells per segment, from the rows of the weighted inertias."""
    return data.weighted_inertias.shape[0] // data.segment_lengths.shape[0]


@wp.func
def _node_is_active(data: InertialForceAndJVPData, node: int) -> bool:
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
    data: InertialForceAndJVPData, segment: int, cell: int, local: int
) -> int:
    """Global velocity index of a node's local coordinate, or -1 for padding."""
    if cell < 0:
        return data.joint_local_to_global[segment, local]
    return data.link_local_to_global[segment, local]


@wp.func
def inertial_gather_at(data: InertialForceAndJVPData, world: int, index: int):
    """Gather one padded link coordinate of the state and direction.

    Args:
        data: Kernel inputs and workspace.
        world: World index.
        index: Flattened segment and link-local coordinate index.

    Returns:
        None. Writes the ``*_link`` rows of the world; padding is zero.
    """
    width = data.link_local_to_global.shape[1]
    segment, local = index // width, index % width
    row = world * data.segment_lengths.shape[0] + segment
    column = data.link_local_to_global[segment, local]
    zero = wp.float64(0.0)
    data.q_link[row, local] = zero
    data.v_link[row, local] = zero
    data.a_link[row, local] = zero
    data.dq_link[row, local] = zero
    data.dv_link[row, local] = zero
    data.da_link[row, local] = zero
    if column >= 0:
        data.q_link[row, local] = data.q_internal[world, column]
        data.v_link[row, local] = data.v_internal[world, column]
        data.a_link[row, local] = data.a_internal[world, column]
        data.dq_link[row, local] = data.dq[world, column]
        data.dv_link[row, local] = data.dv[world, column]
        data.da_link[row, local] = data.da[world, column]


@wp.func
def _cell_rates(
    data: InertialForceAndJVPData,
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
def _cell_columns(data: InertialForceAndJVPData, segment: int, cell: int, local: int):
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
def inertial_node_terms_at(data: InertialForceAndJVPData, world: int, node: int):
    """Prepare the transport, local motion and its variations of one node.

    The twist, its rates and their variations are assembled from the strain
    samples before calling ``local_motion_directional_derivatives``. For a
    Magnus cell with strain samples ``xi`` affine in the coordinates,

    - ``omega_dot = J(xi_dot)`` and
      ``omega_ddot = J(xi_ddot) + H(xi_dot, xi_dot)``,
    - ``d(omega) = J(dxi)``, ``d(omega_dot) = J(dxi_dot) + H(xi_dot, dxi)``,
    - ``d(omega_ddot) = J(dxi_ddot) + H(xi_ddot, dxi) + 2 H(xi_dot, dxi_dot)``,

    with ``J`` and ``H`` the Magnus Jacobian and Hessian actions and ``dxi``,
    ``dxi_dot`` and ``dxi_ddot`` the strain actions of ``dq``, ``dv`` and
    ``da``. A joint is linear, so its terms are basis actions.

    Args:
        data: Kernel inputs and workspace.
        world: World index.
        node: Chain node.

    Returns:
        None. Writes ``node_adjoint``, ``node_terms`` and ``node_columns`` of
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
    omega_direction = Vec6d()
    omega_dot_direction = Vec6d()
    omega_ddot_direction = Vec6d()
    xi1 = Vec6d()
    xi2 = Vec6d()
    dxi1 = Vec6d()
    dxi2 = Vec6d()
    alpha = wp.float64(0.0)
    coefficient = wp.float64(0.0)
    adjoint = Mat66d()
    if cell < 0:
        joints = data.joint_local_to_global
        joint_basis = data.joint_basis
        omega = _joint_strain(
            joint_basis, data.joint_reference, data.q_internal, joints, world, segment
        )
        omega_dot = _joint_strain_rate(
            joint_basis, data.v_internal, joints, world, segment
        )
        omega_ddot = _joint_strain_rate(
            joint_basis, data.a_internal, joints, world, segment
        )
        omega_direction = _joint_strain_rate(
            joint_basis, data.dq, joints, world, segment
        )
        omega_dot_direction = _joint_strain_rate(
            joint_basis, data.dv, joints, world, segment
        )
        omega_ddot_direction = _joint_strain_rate(
            joint_basis, data.da, joints, world, segment
        )
        adjoint = _inverse_adjoint(omega)
    else:
        item = segment * cells + cell
        row = world * data.segment_lengths.shape[0] + segment
        state = evaluate_cell_kinematics(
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
        xi1, xi2 = state[_XI1], state[_XI2]
        xi_dot1, xi_dot2 = state[_XID1], state[_XID2]
        alpha, coefficient = state[_ALPHA, 0], state[_COMMUTATOR, 0]
        omega, omega_dot = state[_MAGNUS], state[_MAGNUS_DOT]
        xi_ddot1, xi_ddot2 = _cell_rates(data, data.a_link, segment, cell, row)
        dxi1, dxi2 = _cell_rates(data, data.dq_link, segment, cell, row)
        dxi_dot1, dxi_dot2 = _cell_rates(data, data.dv_link, segment, cell, row)
        dxi_ddot1, dxi_ddot2 = _cell_rates(data, data.da_link, segment, cell, row)
        for i in range(6):
            for j in range(6):
                adjoint[i, j] = cell_adjoint_entry(state, i, j)
        omega_ddot = magnus_jacobian_action(
            xi1, xi2, xi_ddot1, xi_ddot2, alpha, coefficient
        ) + magnus_hessian_action(xi_dot1, xi_dot2, xi_dot1, xi_dot2, coefficient)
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

    angle_sq = _angular_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(angle_sq)
    c_rate = (
        wp.float64(2.0)
        * _angular_dot(omega, omega_dot)
        * spatial_left_jacobian_derivatives(angle_sq)
    )
    pose_direction, velocity_direction, acceleration_direction = (
        local_motion_directional_derivatives(
            omega,
            omega_dot,
            omega_ddot,
            omega_direction,
            omega_dot_direction,
            omega_ddot_direction,
        )
    )
    data.node_adjoint[world, node] = adjoint
    data.node_terms[world, node, _OMEGA] = omega
    data.node_terms[world, node, _OMEGA_DIRECTION] = omega_direction
    data.node_terms[world, node, _VELOCITY] = _left_action(omega, omega_dot, c)
    data.node_terms[world, node, _ACCELERATION] = _left_action(
        omega, omega_ddot, c
    ) + _left_total_derivative_action(omega, omega_dot, omega_dot, Vec6d(), c, c_rate)
    data.node_terms[world, node, _POSE_DIRECTION] = pose_direction
    data.node_terms[world, node, _VELOCITY_DIRECTION] = velocity_direction
    data.node_terms[world, node, _ACCELERATION_DIRECTION] = acceleration_direction

    for local in range(data.link_local_to_global.shape[1]):
        if _node_coordinate(data, segment, cell, local) >= 0:
            # Twist basis column B e and its variation D(B)[dq] e. A joint
            # basis is constant.
            basis = Vec6d()
            basis_direction = Vec6d()
            if cell < 0:
                basis = _joint_basis_column(data.joint_basis, segment, local)
            else:
                b1, b2 = _cell_columns(data, segment, cell, local)
                basis = magnus_jacobian_action(xi1, xi2, b1, b2, alpha, coefficient)
                basis_direction = magnus_hessian_action(b1, b2, dxi1, dxi2, coefficient)
            data.node_columns[world, node, _SUBSPACE, local] = _left_action(
                omega, basis, c
            )
            data.node_columns[world, node, _BASIS, local] = basis
            data.node_columns[world, node, _BASIS_DIRECTION, local] = _left_action(
                omega, basis_direction, c
            )


@wp.func
def _node_mass(data: InertialForceAndJVPData, segment: int, cell: int) -> int:
    """Row of a node's weighted inertia, or -1 for joints and massless cells."""
    points = _mass_points(data)
    if cell < 0 or cell >= points:
        return -1
    return segment * points + cell


@wp.func
def inertial_chain_at(data: InertialForceAndJVPData, world: int, unused: int):
    """Sweep the chain and project the inertial force and its variation.

    From base to tip, with node transport ``X``, local motion ``r`` and
    ``rho`` and pose variation ``p = T @ d(omega)``,

    - ``eta = X (eta_parent + r)``,
    - ``eta_dot = X (eta_dot_parent + rho + [eta_parent, r])``,
    - ``d(eta) = X (d(eta_parent) + d(r) - [p, eta_parent + r])``,
    - ``d(eta_dot) = X (d(eta_dot_parent) + d(rho) + [d(eta_parent), r]
      + [eta_parent, d(r)] - [p, eta_dot_parent + rho + [eta_parent, r]])``,

    because ``d(X) = -X ad(p)``. The node force is
    ``F = M eta_dot - ad(eta).T M eta``. From tip to base,
    ``W = X.T (W_child + F)`` and ``d(W) = X.T (d(W_child) + d(F)) - ad(p).T W``.
    With ``S = T B``, each coordinate receives ``(S e).T W`` and
    ``d((S e).T W) = (S e).T d(W) + (B e).T d(T.T) W + (D(B)[dq] e).T T.T W``.

    Args:
        data: Kernel inputs and workspace.
        world: World index.
        unused: Index of the single lane per world.

    Returns:
        None. Writes ``node_forces`` of active nodes, ``force`` and
        ``force_jvp``.
    """
    cells = data.num_cells[0]
    nodes = data.segment_lengths.shape[0] * (cells + 1)
    velocity = Vec6d()
    velocity_direction = Vec6d()
    # Gravity enters as a base acceleration and shares its transport. A fixed
    # base has no motion variation.
    acceleration = Vec6d()
    for row in range(6):
        acceleration[row] = -data.gravity_base[row]
    acceleration_direction = Vec6d()
    for node in range(nodes):
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            adjoint = data.node_adjoint[world, node]
            r = data.node_terms[world, node, _VELOCITY]
            rho = data.node_terms[world, node, _ACCELERATION]
            p = data.node_terms[world, node, _POSE_DIRECTION]
            dr = data.node_terms[world, node, _VELOCITY_DIRECTION]
            drho = data.node_terms[world, node, _ACCELERATION_DIRECTION]
            plus_v = velocity + r
            plus_a = acceleration + rho + _ad_action(velocity, r)
            plus_dv = velocity_direction + dr - _ad_action(p, plus_v)
            plus_da = (
                acceleration_direction
                + drho
                + _ad_action(velocity_direction, r)
                + _ad_action(velocity, dr)
                - _ad_action(p, plus_a)
            )
            velocity = adjoint * plus_v
            acceleration = adjoint * plus_a
            velocity_direction = adjoint * plus_dv
            acceleration_direction = adjoint * plus_da
            force = Vec6d()
            force_direction = Vec6d()
            item = _node_mass(data, segment, cell)
            if item >= 0:
                masses = data.weighted_inertias
                momentum = spatial_mass_action(masses, item, velocity)
                force = spatial_mass_action(
                    masses, item, acceleration
                ) + momentum_wrench(velocity, momentum)
                force_direction = (
                    spatial_mass_action(masses, item, acceleration_direction)
                    + momentum_wrench(velocity_direction, momentum)
                    + momentum_wrench(
                        velocity, spatial_mass_action(masses, item, velocity_direction)
                    )
                )
            data.node_forces[world, node, 0] = force
            data.node_forces[world, node, 1] = force_direction

    for row in range(data.force.shape[1]):
        data.force[world, row] = wp.float64(0.0)
        data.force_jvp[world, row] = wp.float64(0.0)
    wrench = Vec6d()
    wrench_direction = Vec6d()
    node = nodes - 1
    while node >= 0:
        if _node_is_active(data, node):
            segment = node // (cells + 1)
            cell = node % (cells + 1) - 1
            transpose = wp.transpose(data.node_adjoint[world, node])
            wrench = transpose * (wrench + data.node_forces[world, node, 0])
            # momentum_wrench(p, W) = -ad(p).T W.
            wrench_direction = transpose * (
                wrench_direction + data.node_forces[world, node, 1]
            ) + momentum_wrench(data.node_terms[world, node, _POSE_DIRECTION], wrench)
            # d(T.T) W along d(omega), with W held fixed.
            moved = wrench_projection_directional_derivative(
                data.node_terms[world, node, _OMEGA],
                wrench,
                data.node_terms[world, node, _OMEGA_DIRECTION],
            )
            for local in range(data.link_local_to_global.shape[1]):
                index = _node_coordinate(data, segment, cell, local)
                if index >= 0:
                    subspace = data.node_columns[world, node, _SUBSPACE, local]
                    data.force[world, index] += wp.dot(subspace, wrench)
                    data.force_jvp[world, index] += (
                        wp.dot(subspace, wrench_direction)
                        + wp.dot(data.node_columns[world, node, _BASIS, local], moved)
                        + wp.dot(
                            data.node_columns[world, node, _BASIS_DIRECTION, local],
                            wrench,
                        )
                    )
        node -= 1


@wp.kernel(enable_backward=False)
def homogeneous_inertial_gather_kernel(data: InertialForceAndJVPData):
    """Launch over ``(E, S * D)``: stage 1, the padded link values."""
    world, index = wp.tid()
    inertial_gather_at(data, world, index)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_node_terms_kernel(data: InertialForceAndJVPData):
    """Launch over ``(E, P)``: stage 2, the node terms."""
    world, node = wp.tid()
    inertial_node_terms_at(data, world, node)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_chain_kernel(data: InertialForceAndJVPData):
    """Launch over ``(E, 1)``: stage 3, the chain sweep and projection."""
    world, unused = wp.tid()
    inertial_chain_at(data, world, unused)


def launch_homogeneous_inertial_force_and_jvp(
    q_internal: wp.array2d[wp.float64],
    v_internal: wp.array2d[wp.float64],
    a_internal: wp.array2d[wp.float64],
    dq: wp.array2d[wp.float64],
    dv: wp.array2d[wp.float64],
    da: wp.array2d[wp.float64],
    joint_basis: wp.array2d[wp.float64],
    joint_reference: wp.array2d[wp.float64],
    joint_local_to_global: wp.array2d[wp.int32],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_basis_z1: wp.array2d[wp.float64],
    link_basis_z2: wp.array2d[wp.float64],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    weighted_inertias: wp.array2d[wp.float64],
    gravity_base: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    a_link: wp.array2d[wp.float64],
    dq_link: wp.array2d[wp.float64],
    dv_link: wp.array2d[wp.float64],
    da_link: wp.array2d[wp.float64],
    node_adjoint: wp.array2d[Mat66d],
    node_terms: wp.array3d[Vec6d],
    node_columns: wp.array4d[Vec6d],
    node_forces: wp.array3d[Vec6d],
    force: wp.array2d[wp.float64],
    force_jvp: wp.array2d[wp.float64],
):
    """Launch the inertial force and its JVP for a homogeneous fixed-base batch.

    All worlds use the same structural dimensions and coordinate layout, with one
    direction per world. Dimensions: E = worlds, S = segments, C = cells per
    segment, N = velocities, D = padded local coordinates and
    P = S * (C + 1) chain nodes.

    Shared across worlds: ``joint_basis``, ``joint_reference``,
    ``joint_local_to_global``, ``link_local_to_global``, ``link_basis_rows``,
    ``link_basis_z1``, ``link_basis_z2``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``weighted_inertias``, ``gravity_base``, ``num_cells``,
    ``link_constant_strain``.

    State, direction, workspace and output arrays carry the world axis. Their
    values may differ by world.

    The launcher derives its work grid from these common dimensions and enqueues
    the gather, node and chain kernels on the current Warp stream.

    Args:
        q_internal: Configurations ``(E, N)``.
        v_internal: Velocities ``(E, N)``.
        a_internal: Accelerations ``(E, N)``.
        dq: Configuration directions ``(E, N)``.
        dv: Velocity directions ``(E, N)``.
        da: Acceleration directions ``(E, N)``.
        joint_basis: Flattened padded joint bases ``(S * 6, D)``.
        joint_reference: Reference joint strains ``(S, 6)``.
        joint_local_to_global: Padded local-to-active joint-coordinate map.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_basis_z1: Sparse link basis values at first Magnus nodes
            ``(S * C, D)``.
        link_basis_z2: Sparse link basis values at second Magnus nodes.
        link_reference_z1: Reference strain at first Magnus nodes ``(S * C, 6)``.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        cell_widths: Normalized width of every cell ``(S * C,)``.
        weighted_inertias: Weighted spatial inertias with 6 or 36 entries and the
            same number of massive cells in every segment.
        gravity_base: Spatial gravity acceleration in the base frame.
        num_cells: One-entry array containing the padded cell count.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        q_link: Caller-owned padded link configurations ``(E * S, D)``.
        v_link: Caller-owned padded link velocities.
        a_link: Caller-owned padded link accelerations.
        dq_link: Caller-owned padded link configuration directions.
        dv_link: Caller-owned padded link velocity directions.
        da_link: Caller-owned padded link acceleration directions.
        node_adjoint: Caller-owned node inverse adjoints ``(E, P)``.
        node_terms: Caller-owned node motion terms ``(E, P, NODE_FIELDS)``.
        node_columns: Caller-owned projection columns
            ``(E, P, COLUMN_FIELDS, D)``.
        node_forces: Caller-owned node wrenches and variations ``(E, P, 2)``.
        force: Caller-owned inertial force output ``(E, N)``.
        force_jvp: Caller-owned inertial force variation output ``(E, N)``.

    Returns:
        None. Inertial force kernels are enqueued on the current Warp stream.
    """
    data = InertialForceAndJVPData()
    data.q_internal = q_internal
    data.v_internal = v_internal
    data.a_internal = a_internal
    data.dq = dq
    data.dv = dv
    data.da = da
    data.joint_basis = joint_basis
    data.joint_reference = joint_reference
    data.joint_local_to_global = joint_local_to_global
    data.link_local_to_global = link_local_to_global
    data.link_basis_rows = link_basis_rows
    data.link_basis_z1 = link_basis_z1
    data.link_basis_z2 = link_basis_z2
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.cell_widths = cell_widths
    data.weighted_inertias = weighted_inertias
    data.gravity_base = gravity_base
    data.num_cells = num_cells
    data.link_constant_strain = link_constant_strain
    data.q_link = q_link
    data.v_link = v_link
    data.a_link = a_link
    data.dq_link = dq_link
    data.dv_link = dv_link
    data.da_link = da_link
    data.node_adjoint = node_adjoint
    data.node_terms = node_terms
    data.node_columns = node_columns
    data.node_forces = node_forces
    data.force = force
    data.force_jvp = force_jvp
    worlds, nodes = node_terms.shape[0], node_terms.shape[1]
    wp.launch(
        homogeneous_inertial_gather_kernel,
        dim=(worlds, link_local_to_global.size),
        inputs=[data],
    )
    wp.launch(
        homogeneous_inertial_node_terms_kernel, dim=(worlds, nodes), inputs=[data]
    )
    wp.launch(homogeneous_inertial_chain_kernel, dim=(worlds, 1), inputs=[data])


def prepared_inertial_force_and_jvp(
    operands: RodOperands, batch_size: int, device
) -> Callable[..., None]:
    """Copy fixed-base rod operands and allocate the inertial JVP workspace.

    Args:
        operands: Fixed-base PCS or GVS rod operands with a fixed strain basis.
        batch_size: Number of worlds.
        device: Target Warp device.

    Returns:
        Callable taking ``q, v, a, dq, dv, da`` and the pair of force and force
        variation outputs, every array of shape ``(E, N)``.
    """
    segments, cells, width = (
        int(operands.num_segments),
        int(operands.num_cells),
        int(operands.max_dof),
    )
    items = segments * cells
    nodes = segments * (cells + 1)
    masses = np.asarray(operands.weighted_inertias)
    constants = (
        array(np.reshape(operands.joint_basis, (segments * 6, width)), device),
        array(np.reshape(operands.joint_reference, (segments, 6)), device),
        array(operands.joint_local_to_global, device),
        array(operands.link_local_to_global, device),
        array(operands.link_basis_rows, device),
        array(np.reshape(operands.link_basis_z1_values, (items, width)), device),
        array(np.reshape(operands.link_basis_z2_values, (items, width)), device),
        array(np.reshape(operands.link_reference_z1, (items, 6)), device),
        array(np.reshape(operands.link_reference_z2, (items, 6)), device),
        array(operands.segment_lengths, device),
        array(np.reshape(operands.cell_widths, (items,)), device),
        array(masses.reshape(-1, masses.shape[-1]), device),
        array(operands.gravity_base, device),
        array([cells], device),
        array(operands.link_constant_strain, device),
    )
    links = workspace(
        dict.fromkeys(
            ("q", "v", "a", "dq", "dv", "da"), (batch_size * segments, width)
        ),
        device,
    )
    nodes_workspace = (
        wp.empty((batch_size, nodes), dtype=Mat66d, device=device),
        wp.empty((batch_size, nodes, NODE_FIELDS), dtype=Vec6d, device=device),
        wp.empty((batch_size, nodes, COLUMN_FIELDS, width), dtype=Vec6d, device=device),
        wp.empty((batch_size, nodes, 2), dtype=Vec6d, device=device),
    )

    def launch(q, v, a, dq, dv, da, outputs):
        """Write the inertial force and its variation along one direction per world.

        Args:
            q: Configurations.
            v: Velocities.
            a: Accelerations.
            dq: Configuration directions.
            dv: Velocity directions.
            da: Acceleration directions.
            outputs: Inertial force and force variation arrays.

        Returns:
            None. Writes both output arrays.
        """
        launch_homogeneous_inertial_force_and_jvp(
            q, v, a, dq, dv, da, *constants, *links, *nodes_workspace, *outputs
        )

    return launch


__all__ = [
    "InertialForceAndJVPData",
    "homogeneous_inertial_chain_kernel",
    "homogeneous_inertial_gather_kernel",
    "homogeneous_inertial_node_terms_kernel",
    "inertial_chain_at",
    "inertial_gather_at",
    "inertial_node_terms_at",
    "launch_homogeneous_inertial_force_and_jvp",
    "prepared_inertial_force_and_jvp",
]
