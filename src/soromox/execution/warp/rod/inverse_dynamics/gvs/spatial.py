# ruff: noqa: UP018
"""Analytical inertial force and its JVP for fixed and floating spatial rods.

The kernels evaluate ``I(q, v, a) = M(q) @ a + C(q, v) @ v + G(q)`` for every
state and its derivative ``DI[dq, dv, da]`` along ``D`` directions per state,
for GVS rods with constant joint bases and affine strain samples. The
recurrence uses the layout of
:class:`~soromox.execution.warp.rod.operands.SpatialRodOperands`. Constant links use
the same recurrence with coincident strain samples. Direction rows are
ordered by state, so row ``e * D + d`` belongs to state ``e``.

The launch shares the state terms across directions and runs seven stages:

1. Gather link coordinates and their directions in the padded link layout.
2. Evaluate the pose, twist and local motion of each active node.
3. Evaluate the variations of the twist and local motion of each node.
4. Sweep body motion from base to tip, then wrenches from tip to base.
5. Sweep the variations, reusing the composite wrenches of the state.
6. Project each node wrench and its variation onto the strain samples.
7. Reduce the projections independently for each joint and link coordinate.

With one direction on CUDA, fuse stages 2 and 3 per node and stages 4 and 5
per state. Each thread then owns both the value and its variation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import array
from soromox.execution.warp.common.floating_base import (
    _root_rotation,
)
from soromox.execution.warp.common.joints import (
    _joint_basis_column,
    _joint_strain,
    _joint_strain_rate,
)
from soromox.execution.warp.common.magnus import (
    magnus_hessian_action,
    magnus_jacobian_action,
)
from soromox.execution.warp.common.motion_subspace.se3 import (
    local_motion_directional_derivatives,
)
from soromox.execution.warp.common.se3 import (
    _ad_action,
    _transport_motion,
    _transport_wrench,
)
from soromox.execution.warp.common.spatial import (
    _rotate_spatial_vector,
    momentum_wrench,
)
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
    evaluate_cell_kinematics,
)
from soromox.execution.warp.rod.operands import (
    FloatingSpatialRodOperands,
    SpatialRodOperands,
)

from ..common import direction_rows, prepare_launch
from ..spatial_motion import (
    local_motion,
    project_wrench_and_direction,
    root_state,
    root_state_direction,
)

wp.set_module_options({"enable_backward": False})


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
DIRECTION_FIELDS = 6
_OMEGA_DIRECTION = wp.constant(0)
_POSE_DIRECTION = wp.constant(1)
_VELOCITY_DIRECTION = wp.constant(2)
_ACCELERATION_DIRECTION = wp.constant(3)
_SAMPLE1_DIRECTION = wp.constant(4)
_SAMPLE2_DIRECTION = wp.constant(5)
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
        node_rotation: Rotation from the proximal to the node frame, shape ``(E, P)``.
        node_translation: Node origin in the proximal frame, shape ``(E, P)``.
        node_state: Twist, local motion and Magnus samples, shape
            ``(E, P, STATE_FIELDS)``.
        chain: Active node and corresponding inertia index (-1 for massless nodes).
        projection: Wrenches at the two strain samples, shape ``(E, P, 2)``.
        node_motion: Node inertial wrench and composite wrench, shape
            ``(E, P, MOTION_FIELDS)``.
        node_directions: Twist and local motion variations, shape
            ``(E * D, P, DIRECTION_FIELDS)``.
        projection_directions: Sample wrench directions, shape ``(E * D, P, 2)``.
        node_force_directions: Inertial wrench directions overwritten by their
            composite values during the return sweep, shape ``(E * D, P)``.
        force: Output inertial force, shape ``(E, N)``.
        force_jvp: Output inertial force variation, shape ``(E * D, N)``.
    """

    floating: bool
    root_wrench: wp.array[wp.spatial_vectord]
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
    node_rotation: wp.array2d[wp.mat33d]
    node_translation: wp.array2d[wp.vec3d]
    node_state: wp.array3d[wp.spatial_vectord]
    chain: wp.array[wp.vec2i]
    projection: wp.array3d[wp.spatial_vectord]
    node_motion: wp.array3d[wp.spatial_vectord]
    node_directions: wp.array3d[wp.spatial_vectord]
    projection_directions: wp.array3d[wp.spatial_vectord]
    node_force_directions: wp.array2d[wp.spatial_vectord]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]


@wp.func
def _directions(data: SpatialInertialForceAndJVPData) -> int:
    """Count the directions associated with each state.

    Args:
        data: Configuration rows and their consecutive direction rows.

    Returns:
        Number of seed rows per state.
    """
    return data.dq.shape[0] // data.q.shape[0]


@wp.func
def _mass_points(data: SpatialInertialForceAndJVPData) -> int:
    """Count cells with inertia in each segment.

    Args:
        data: Segment lengths and flattened rows of weighted inertias.

    Returns:
        Number of inertia rows per segment, including a tip row when present.
    """
    return data.weighted_inertias.shape[0] // data.segment_lengths.shape[0]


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
def inertial_state_terms_at(
    data: SpatialInertialForceAndJVPData, state: int, node: int
):
    """Prepare the transport, twist and local motion of one node.

    For a Magnus cell with strain samples ``xi`` affine in the coordinates,
    ``omega_dot = J(xi_dot)`` and ``omega_ddot = J(xi_ddot) + H(xi_dot, xi_dot)``,
    with ``J`` and ``H`` the Magnus Jacobian and Hessian actions. A joint is
    linear, so its terms are basis actions.

    Args:
        data: Kernel inputs and workspace.
        state: State index.
        node: Chain node.

    Returns:
        None. Writes the node rotation, translation and local state.
    """
    cells = data.num_cells[0]
    segment = node // (cells + 1)
    cell = node % (cells + 1) - 1
    omega = wp.spatial_vectord()
    omega_dot = wp.spatial_vectord()
    omega_ddot = wp.spatial_vectord()
    xi1 = wp.spatial_vectord()
    xi2 = wp.spatial_vectord()
    xi_dot1 = wp.spatial_vectord()
    xi_dot2 = wp.spatial_vectord()
    xi_ddot1 = wp.spatial_vectord()
    xi_ddot2 = wp.spatial_vectord()
    alpha = wp.float64(0.0)
    coefficient = wp.float64(0.0)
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
        omega_ddot = magnus_jacobian_action(
            xi1, xi2, xi_ddot1, xi_ddot2, alpha, coefficient
        ) + magnus_hessian_action(xi_dot1, xi_dot2, xi_dot1, xi_dot2, coefficient)

    inverse, translation, velocity, acceleration = local_motion(
        omega, omega_dot, omega_ddot
    )
    data.node_rotation[state, node] = inverse
    data.node_translation[state, node] = translation
    data.node_state[state, node, _OMEGA] = omega
    data.node_state[state, node, _OMEGA_DOT] = omega_dot
    data.node_state[state, node, _OMEGA_DDOT] = omega_ddot
    data.node_state[state, node, _VELOCITY] = velocity
    data.node_state[state, node, _ACCELERATION] = acceleration
    data.node_state[state, node, _SAMPLE1] = xi1
    data.node_state[state, node, _SAMPLE2] = xi2
    data.node_state[state, node, _SAMPLE_DOT1] = xi_dot1
    data.node_state[state, node, _SAMPLE_DOT2] = xi_dot2
    data.node_state[state, node, _SAMPLE_DDOT1] = xi_ddot1
    data.node_state[state, node, _SAMPLE_DDOT2] = xi_ddot2
    scalars = wp.spatial_vectord()
    scalars[0] = alpha
    scalars[1] = coefficient
    data.node_state[state, node, _SCALARS] = scalars


@wp.func
def inertial_direction_terms_at(
    data: SpatialInertialForceAndJVPData, row: int, node: int
):
    """Vary the samples, twist and local motion of one node along a direction.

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
        None. Writes ``node_directions`` for the active node.
    """
    cells = data.num_cells[0]
    segment = node // (cells + 1)
    cell = node % (cells + 1) - 1
    state = row // _directions(data)
    omega = data.node_state[state, node, _OMEGA]
    omega_direction = wp.spatial_vectord()
    omega_dot_direction = wp.spatial_vectord()
    omega_ddot_direction = wp.spatial_vectord()
    xi1 = data.node_state[state, node, _SAMPLE1]
    xi2 = data.node_state[state, node, _SAMPLE2]
    coefficient = data.node_state[state, node, _SCALARS][1]
    dxi1 = wp.spatial_vectord()
    dxi2 = wp.spatial_vectord()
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

    if cell >= 0 and data.link_constant_strain[segment] == 0:
        data.node_directions[row, node, _SAMPLE1_DIRECTION] = dxi1
        data.node_directions[row, node, _SAMPLE2_DIRECTION] = dxi2


def _make_chain_sweep(*, write_state: bool, directional: bool) -> wp.Function:
    """Specialize the spatial sweep for values, directions or both.

    Args:
        write_state: Compute and store the state wrenches. Only one thread
            per state may write them.
        directional: Propagate the variation of each motion and wrench.

    Returns:
        A Warp function for one state or direction row. Separate direction
        sweeps recompute body motion in registers and read shared wrenches.
    """

    @wp.func
    def sweep(data: SpatialInertialForceAndJVPData, row: int, unused: int):
        """Transport motion from base to tip, then wrenches from tip to base.

        With node transport X, local motion r and local acceleration rho,
        eta = X (eta_parent + r) and
        eta_dot = X (eta_dot_parent + rho + [eta_parent, r]).
        The pose variation p = T d(omega) gives dX = -X ad(p).
        In the reverse sweep W = X.T (W_child + F), so
        dW = X.T (dW_child + dF) - ad(p).T W.

        Args:
            data: Kernel inputs and workspace.
            row: State index for values or direction index for variations.
            unused: Index of the single lane per row.

        Returns:
            None. Writes the requested wrenches and floating base forces.
        """
        nodes = data.chain.shape[0]
        state = row
        if wp.static(directional and not write_state):
            state = row // _directions(data)
        velocity = wp.spatial_vectord()
        acceleration = wp.spatial_vectord()
        velocity_direction = wp.spatial_vectord()
        acceleration_direction = wp.spatial_vectord()
        rotation = wp.mat33d()
        angle = wp.spatial_vectord()
        if data.floating:
            rotation = _root_rotation(data.q, state)
            velocity, rotated, bias = root_state(data, state, rotation)
            acceleration = rotated + bias
            if wp.static(directional):
                angle, velocity_direction, acceleration_direction = (
                    root_state_direction(data, state, row, rotation, velocity, rotated)
                )
        else:
            for index in range(6):
                acceleration[index] = -data.gravity[index]

        for slot in range(nodes):
            node = data.chain[slot][0]
            inverse = data.node_rotation[state, node]
            translation = data.node_translation[state, node]
            r = data.node_state[state, node, _VELOCITY]
            rho = data.node_state[state, node, _ACCELERATION]
            entry_velocity = velocity + r
            entry_acceleration = acceleration + rho + _ad_action(velocity, r)
            if wp.static(directional):
                p = data.node_directions[row, node, _POSE_DIRECTION]
                dr = data.node_directions[row, node, _VELOCITY_DIRECTION]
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
                velocity_direction = _transport_motion(
                    inverse, translation, entry_velocity_direction
                )
                acceleration_direction = _transport_motion(
                    inverse, translation, entry_acceleration_direction
                )
            velocity = _transport_motion(inverse, translation, entry_velocity)
            acceleration = _transport_motion(inverse, translation, entry_acceleration)
            force = wp.spatial_vectord()
            force_direction = wp.spatial_vectord()
            item = data.chain[slot][1]
            if item >= 0:
                masses = data.weighted_inertias
                momentum = spatial_mass_action(masses, item, velocity)
                if wp.static(write_state):
                    force = spatial_mass_action(
                        masses, item, acceleration
                    ) + momentum_wrench(velocity, momentum)
                if wp.static(directional):
                    force_direction = (
                        spatial_mass_action(masses, item, acceleration_direction)
                        + momentum_wrench(velocity_direction, momentum)
                        + momentum_wrench(
                            velocity,
                            spatial_mass_action(masses, item, velocity_direction),
                        )
                    )
            if wp.static(write_state):
                data.node_motion[state, node, _FORCE] = force
            if wp.static(directional):
                data.node_force_directions[row, node] = force_direction

        wrench = wp.spatial_vectord()
        wrench_direction = wp.spatial_vectord()
        for offset in range(nodes):
            node = data.chain[nodes - 1 - offset][0]
            inverse = data.node_rotation[state, node]
            translation = data.node_translation[state, node]
            if wp.static(write_state):
                wrench = _transport_wrench(
                    inverse, translation, wrench + data.node_motion[state, node, _FORCE]
                )
                data.node_motion[state, node, _WRENCH] = wrench
            else:
                wrench = data.node_motion[state, node, _WRENCH]
            if wp.static(directional):
                # momentum_wrench(p, W) = -ad(p).T W.
                wrench_direction = _transport_wrench(
                    inverse,
                    translation,
                    wrench_direction + data.node_force_directions[row, node],
                ) + momentum_wrench(
                    data.node_directions[row, node, _POSE_DIRECTION], wrench
                )
                data.node_force_directions[row, node] = wrench_direction
        if data.floating:
            if wp.static(write_state):
                data.root_wrench[state] = wrench
                world = _rotate_spatial_vector(wp.transpose(rotation), wrench)
                for k in range(6):
                    data.force[state, k] = world[k]
            if wp.static(directional):
                # Both the accumulated wrench and its world axes vary.
                world_direction = _rotate_spatial_vector(
                    wp.transpose(rotation),
                    wrench_direction + _ad_action(angle, data.root_wrench[state]),
                )
                for k in range(6):
                    data.force_jvp[row, k] = world_direction[k]

    return sweep


inertial_state_chain_at = _make_chain_sweep(write_state=True, directional=False)
inertial_direction_chain_at = _make_chain_sweep(write_state=False, directional=True)
_single_chain_at = _make_chain_sweep(write_state=True, directional=True)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_projection_kernel(data: SpatialInertialForceAndJVPData):
    """Project a composite wrench and its variation onto the two strain samples.

    For the half swap P, ad(x).T = P ad(-x) P, so T(x).T = P T(-x) P.
    Differentiate T.T W once per node, then apply the transpose of the
    Magnus Jacobian. Its two blocks are alpha I - c ad(xi2).T and
    alpha I + c ad(xi1).T. Varying the blocks accounts for D(B)[dq].

    Args:
        data: Node twists, strain samples, accumulated wrenches and their variations.

    Returns:
        None. Stores joint or strain sample projections once per state and the
        corresponding variations for each direction.
    """
    row, slot = wp.tid()
    node = data.chain[slot][0]
    directions = _directions(data)
    state = row // directions
    omega = data.node_state[state, node, _OMEGA]
    domega = data.node_directions[row, node, _OMEGA_DIRECTION]
    value, tangent = project_wrench_and_direction(
        omega,
        domega,
        data.node_motion[state, node, _WRENCH],
        data.node_force_directions[row, node],
    )
    stride = data.num_cells[0] + 1
    segment = node // stride
    # Joints use their constant basis directly. For constant strain, both
    # samples coincide and the two bracket contributions cancel.
    first, dfirst = value, tangent
    if node % stride != 0:
        alpha = data.node_state[state, node, _SCALARS][0]
        if data.link_constant_strain[segment] != 0:
            first = wp.float64(2.0) * alpha * value
            dfirst = wp.float64(2.0) * alpha * tangent
        else:
            weight = data.node_state[state, node, _SCALARS][1]
            xi1 = data.node_state[state, node, _SAMPLE1]
            xi2 = data.node_state[state, node, _SAMPLE2]
            dxi1 = data.node_directions[row, node, _SAMPLE1_DIRECTION]
            dxi2 = data.node_directions[row, node, _SAMPLE2_DIRECTION]
            first = alpha * value + weight * momentum_wrench(xi2, value)
            if row % directions == 0:
                data.projection[state, node, 1] = (
                    alpha * value - weight * momentum_wrench(xi1, value)
                )
            dfirst = alpha * tangent + weight * (
                momentum_wrench(xi2, tangent) + momentum_wrench(dxi2, value)
            )
            data.projection_directions[row, node, 1] = alpha * tangent - weight * (
                momentum_wrench(xi1, tangent) + momentum_wrench(dxi1, value)
            )
    if row % directions == 0:
        data.projection[state, node, 0] = first
    data.projection_directions[row, node, 0] = dfirst


@wp.kernel(enable_backward=False)
def homogeneous_inertial_coordinates_kernel(data: SpatialInertialForceAndJVPData):
    """Reduce the sample projections in reverse cell order per local coordinate.

    Each joint or link coordinate belongs to a single segment. Only the first
    direction row writes its state, so the reduction needs no atomics.

    Args:
        data: Joint and link bases, coordinate indices and projected wrenches.

    Returns:
        None. Writes joint and link columns of the generalized force and its JVP.
    """
    row, index = wp.tid()
    width = data.link_local_to_global.shape[1]
    segment, local = index // width, index % width
    directions = _directions(data)
    state = row // directions
    primal = row % directions == 0
    cells = data.num_cells[0]
    joint = segment * (cells + 1)
    joint_column = data.joint_local_to_global[segment, local]
    if joint_column >= 0:
        basis = _joint_basis_column(data.joint_basis, segment, local)
        if primal:
            data.force[state, joint_column] = wp.dot(
                basis, data.projection[state, joint, 0]
            )
        data.force_jvp[row, joint_column] = wp.dot(
            basis, data.projection_directions[row, joint, 0]
        )
    column = data.link_local_to_global[segment, local]
    if column < 0:
        return
    component = data.link_basis_rows[segment, local]
    varying = data.link_constant_strain[segment] == 0
    total = wp.float64(0.0)
    dtotal = wp.float64(0.0)
    count = cells
    if segment == data.segment_lengths.shape[0] - 1:
        count = _mass_points(data)
    for offset in range(count):
        cell = count - 1 - offset
        node = joint + cell + 1
        item = segment * cells + cell
        b1 = data.link_basis_z1[item, local]
        if primal:
            total += b1 * data.projection[state, node, 0][component]
        dtotal += b1 * data.projection_directions[row, node, 0][component]
        if varying:
            b2 = data.link_basis_z2[item, local]
            if primal:
                total += b2 * data.projection[state, node, 1][component]
            dtotal += b2 * data.projection_directions[row, node, 1][component]
    if primal:
        data.force[state, column] = total
    data.force_jvp[row, column] = dtotal


@wp.kernel(enable_backward=False)
def homogeneous_inertial_gather_kernel(data: SpatialInertialForceAndJVPData):
    """Gather link inputs for each direction and padded coordinate.

    Launch over ``(E * D, S * W)``.

    Args:
        data: Global state and seed arrays with segment coordinate indices.

    Returns:
        None. Fills local link arrays, zeroes padding and copies state values only on
        the first direction row.
    """
    row, index = wp.tid()
    inertial_gather_at(data, row, index)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_state_terms_kernel(data: SpatialInertialForceAndJVPData):
    """Evaluate each active joint or cell for every state.

    Args:
        data: Chain indices, joint and strain bases, and state inputs.

    Returns:
        None. Caches node transforms, local motion and strain samples.
    """
    state, slot = wp.tid()
    inertial_state_terms_at(data, state, data.chain[slot][0])


@wp.kernel(enable_backward=False)
def homogeneous_inertial_direction_terms_kernel(data: SpatialInertialForceAndJVPData):
    """Differentiate local terms at each active joint or cell.

    Args:
        data: Chain indices, cached state terms and direction rows.

    Returns:
        None. Stores twist, pose and local motion variations for the chain sweep.
    """
    row, slot = wp.tid()
    inertial_direction_terms_at(data, row, data.chain[slot][0])


@wp.kernel(enable_backward=False)
def homogeneous_inertial_state_chain_kernel(data: SpatialInertialForceAndJVPData):
    """Sweep motion and wrenches along the active chain once per state.

    Launch over ``(E, 1)``.

    Args:
        data: Ordered nodes, local motion, weighted inertias and base data.

    Returns:
        None. Writes node motion and composite wrenches, plus the base effort for
        floating rods.
    """
    state, unused = wp.tid()
    inertial_state_chain_at(data, state, unused)


@wp.kernel(enable_backward=False)
def homogeneous_inertial_direction_chain_kernel(data: SpatialInertialForceAndJVPData):
    """Differentiate both chain sweeps for each direction row.

    Launch over ``(E * D, 1)``.

    Args:
        data: Primal chain motion, wrenches and local directional terms.

    Returns:
        None. Writes composite wrench variations and the base effort variation for
        floating rods.
    """
    row, unused = wp.tid()
    inertial_direction_chain_at(data, row, unused)


@wp.kernel(enable_backward=False)
def _single_terms_kernel(data: SpatialInertialForceAndJVPData):
    """Evaluate each node and its sole direction in the same thread.

    Args:
        data: Active nodes, strain bases and a single seed per state.

    Returns:
        None. Caches node transforms, local terms and their directional variations.
    """
    state, slot = wp.tid()
    node = data.chain[slot][0]
    inertial_state_terms_at(data, state, node)
    inertial_direction_terms_at(data, state, node)


@wp.kernel(enable_backward=False)
def _single_chain_kernel(data: SpatialInertialForceAndJVPData):
    """Propagate each state and its sole direction together.

    Args:
        data: Ordered nodes, weighted inertias and local terms for one direction per
            state.

    Returns:
        None. Writes motion, wrenches and their variations, including floating base
        forces and their JVP when present.
    """
    state, unused = wp.tid()
    _single_chain_at(data, state, unused)


def prepare_inertial_force_and_jvp(
    operands: SpatialRodOperands | FloatingSpatialRodOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Bind spatial rod operands and allocate the inertial JVP workspace.

    Args:
        operands: Spatial rod cells with a fixed strain basis.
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
    floating = isinstance(operands, FloatingSpatialRodOperands)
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
        data.root_wrench = wp.empty(batch_size, dtype=wp.spatial_vectord, device=device)

    # Keep padding at -1. Coordinate and velocity offsets differ by one
    # because the base quaternion has four stored components.
    def indices(mapping, offset):
        """Offset active coordinates while preserving the padding sentinel.

        Args:
            mapping: Local to global coordinate map with negative padding entries.
            offset: Number of base configuration or velocity columns.

        Returns:
            An integer array on the launch device with inactive entries set to -1.
        """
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

    def workspace(shape, dtype=wp.spatial_vectord):
        """Allocate scratch storage for a spatial chain field.

        Args:
            shape: Logical array dimensions with state or direction rows first.
            dtype: Warp element type for each entry.

        Returns:
            An array with the requested shape. On CUDA the first index varies fastest
            to group adjacent rows at a node.
        """
        # Adjacent lanes of a chain sweep visit the same node in different
        # worlds or directions. Keep those rows adjacent in device memory.
        if device.is_cuda:
            return wp.empty(shape[::-1], dtype=dtype, device=device).transpose()
        return wp.empty(shape, dtype=dtype, device=device)

    data.node_rotation = workspace((batch_size, nodes), wp.mat33d)
    data.node_translation = workspace((batch_size, nodes), wp.vec3d)
    data.node_state = workspace((batch_size, nodes, STATE_FIELDS))
    # Bind the chain topology once. Skip identity joints and the massless
    # end of the last segment, whose composite wrench is zero.
    active_joints = (np.asarray(operands.joint_local_to_global) >= 0).any(axis=1) | (
        np.asarray(operands.joint_reference).reshape(segments, 6) != 0
    ).any(axis=1)
    massive = data.weighted_inertias.shape[0] // segments
    chain = []
    for segment, active in enumerate(active_joints):
        joint = segment * (cells + 1)
        if active:
            chain.append((joint, -1))
        for cell in range(massive if segment == segments - 1 else cells):
            item = segment * massive + cell if cell < massive else -1
            chain.append((joint + cell + 1, item))
    data.chain = wp.array(chain, dtype=wp.vec2i, device=device)
    data.projection = workspace((batch_size, nodes, 2))
    data.node_motion = workspace((batch_size, nodes, MOTION_FIELDS))
    data.node_directions = workspace((rows, nodes, DIRECTION_FIELDS))
    data.projection_directions = workspace((rows, nodes, 2))
    data.node_force_directions = workspace((rows, nodes))
    # With multiple directions a kernel boundary must publish state values
    # before the direction threads read them.
    if directions == 1 and device.is_cuda:
        sweeps = (
            (_single_terms_kernel, (batch_size, len(chain))),
            (_single_chain_kernel, (batch_size, 1)),
        )
    else:
        sweeps = (
            (homogeneous_inertial_state_terms_kernel, (batch_size, len(chain))),
            (homogeneous_inertial_direction_terms_kernel, (rows, len(chain))),
            (homogeneous_inertial_state_chain_kernel, (batch_size, 1)),
            (homogeneous_inertial_direction_chain_kernel, (rows, 1)),
        )
    stages = (
        (homogeneous_inertial_gather_kernel, (rows, data.link_local_to_global.size)),
        *sweeps,
        (homogeneous_inertial_projection_kernel, (rows, len(chain))),
        (
            homogeneous_inertial_coordinates_kernel,
            (rows, data.link_local_to_global.size),
        ),
    )
    return prepare_launch(data, stages, device, batch_size, rows, nq, nv)


__all__ = [
    "SpatialInertialForceAndJVPData",
    "homogeneous_inertial_coordinates_kernel",
    "homogeneous_inertial_projection_kernel",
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
