# ruff: noqa: UP018
"""Analytical inertial force and its JVP for fixed and floating spatial rods.

The kernels evaluate ``I(q, v, a) = M(q) @ a + C(q, v) @ v + G(q)`` for every
state and its derivative ``DI[dq, dv, da]`` along ``D`` directions per state,
for GVS rods with constant joint bases and affine strain samples. The
recurrence uses the layout of
:class:`~soromox.execution.warp.rod.operands.SpatialCellOperands`. Constant links use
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
from functools import cache
from typing import NamedTuple

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import array
from soromox.execution.warp.common.joints import (
    _joint_basis_column,
    _joint_strain,
    _joint_strain_rate,
)
from soromox.execution.warp.common.magnus import magnus_acceleration
from soromox.execution.warp.common.motion_subspace.se3 import (
    local_motion_directional_derivatives,
)
from soromox.execution.warp.common.spatial import _load_spatial_vector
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
    cell_kinematics_from_samples,
    evaluate_cell_kinematics,
)
from soromox.execution.warp.rod.operands import SpatialCellOperands

from ..common import direction_rows, prepare_launch
from ..spatial_motion import (
    local_motion,
    project_wrench_and_direction,
)
from . import chain

wp.set_module_options({"enable_backward": False})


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
        link_basis_rows: Strain component per sparse column. Unused for dense bases.
        link_basis_z1: First Gauss samples, shape ``(S * C, W)`` for sparse
            columns or ``(S * C * W, 6)`` for dense columns.
        link_basis_z2: Second Gauss samples in the same layout.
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
    directions = chain.directions_per_state(data)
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
def _dense_samples(
    data: SpatialInertialForceAndJVPData,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    a: wp.array2d[wp.float64],
    item: int,
    row: int,
):
    """Apply each six-component column to all three inputs at both Gauss nodes.

    Args:
        data: Dense spatial basis at both nodes.
        q: Gathered link coordinates or directions.
        v: Gathered velocities or directions.
        a: Gathered accelerations or directions.
        item: Flattened segment and cell index.
        row: Flattened state or direction and segment index.

    Returns:
        Two samples each of strain, rate and acceleration without reference strain.
    """
    x1, x2 = wp.spatial_vectord(), wp.spatial_vectord()
    v1, v2 = wp.spatial_vectord(), wp.spatial_vectord()
    a1, a2 = wp.spatial_vectord(), wp.spatial_vectord()
    width = q.shape[1]
    for i in range(width):
        first = _load_spatial_vector(data.link_basis_z1, item * width + i)
        second = _load_spatial_vector(data.link_basis_z2, item * width + i)
        x1 += first * q[row, i]
        x2 += second * q[row, i]
        v1 += first * v[row, i]
        v2 += second * v[row, i]
        a1 += first * a[row, i]
        a2 += second * a[row, i]
    return x1, x2, v1, v2, a1, a2


class _BasisKernels(NamedTuple):
    """The two local actions and four kernels specialized for one basis layout."""

    state_at: wp.Function
    direction_at: wp.Function
    state: wp.Kernel
    direction: wp.Kernel
    single: wp.Kernel
    coordinates: wp.Kernel


@cache
def _basis_kernels(*, dense: bool) -> _BasisKernels:
    """Specialize only the local basis actions and their transpose.

    Args:
        dense: Whether one coordinate can affect multiple strain components.

    Returns:
        Local state and direction functions, their launch kernels and the
        coordinate reduction. Both layouts use the same gather and sweeps.
    """

    # Compile dense kernels only on demand, independently of the sparse module.
    module = wp.get_module(__name__ + ".dense") if dense else None

    @wp.func(module=module)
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
            if wp.static(dense):
                x1, x2, v1, v2, xi_ddot1, xi_ddot2 = _dense_samples(
                    data, data.q_link, data.v_link, data.a_link, item, row
                )
                kinematics = cell_kinematics_from_samples(
                    x1 + _load_spatial_vector(data.link_reference_z1, item),
                    v1,
                    x2 + _load_spatial_vector(data.link_reference_z2, item),
                    v2,
                    data.segment_lengths[segment],
                    data.cell_widths[item],
                    data.link_constant_strain[segment],
                )
            else:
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
            if wp.static(not dense):
                xi_ddot1, xi_ddot2 = _cell_rates(data, data.a_link, segment, cell, row)
            omega_ddot = magnus_acceleration(
                xi1, xi2, xi_dot1, xi_dot2, xi_ddot1, xi_ddot2, alpha, coefficient
            )

        inverse, translation, velocity, acceleration = local_motion(
            omega, omega_dot, omega_ddot
        )
        data.node_rotation[state, node] = inverse
        data.node_translation[state, node] = translation
        chain.store_node_state(
            data,
            state,
            node,
            omega,
            omega_dot,
            omega_ddot,
            velocity,
            acceleration,
            xi1,
            xi2,
            xi_dot1,
            xi_dot2,
            xi_ddot1,
            xi_ddot2,
        )
        scalars = wp.spatial_vectord()
        scalars[0] = alpha
        scalars[1] = coefficient
        data.node_state[state, node, chain.SCALARS] = scalars

    @wp.func(module=module)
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
        state = row // chain.directions_per_state(data)
        omega = data.node_state[state, node, chain.OMEGA]
        omega_direction = wp.spatial_vectord()
        omega_dot_direction = wp.spatial_vectord()
        omega_ddot_direction = wp.spatial_vectord()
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
            if wp.static(dense):
                dxi1, dxi2, dxi_dot1, dxi_dot2, dxi_ddot1, dxi_ddot2 = _dense_samples(
                    data,
                    data.dq_link,
                    data.dv_link,
                    data.da_link,
                    segment * cells + cell,
                    link,
                )
            else:
                dxi1, dxi2 = _cell_rates(data, data.dq_link, segment, cell, link)
                dxi_dot1, dxi_dot2 = _cell_rates(
                    data, data.dv_link, segment, cell, link
                )
                dxi_ddot1, dxi_ddot2 = _cell_rates(
                    data, data.da_link, segment, cell, link
                )
            omega_direction, omega_dot_direction, omega_ddot_direction = (
                chain.cell_directions(
                    data,
                    state,
                    node,
                    dxi1,
                    dxi2,
                    dxi_dot1,
                    dxi_dot2,
                    dxi_ddot1,
                    dxi_ddot2,
                )
            )

        pose_direction, velocity_direction, acceleration_direction = (
            local_motion_directional_derivatives(
                omega,
                data.node_state[state, node, chain.OMEGA_DOT],
                data.node_state[state, node, chain.OMEGA_DDOT],
                omega_direction,
                omega_dot_direction,
                omega_ddot_direction,
            )
        )
        data.node_directions[row, node, chain.OMEGA_DIRECTION] = omega_direction
        data.node_directions[row, node, chain.POSE_DIRECTION] = pose_direction
        data.node_directions[row, node, chain.VELOCITY_DIRECTION] = velocity_direction
        data.node_directions[row, node, chain.ACCELERATION_DIRECTION] = (
            acceleration_direction
        )

        if cell >= 0 and data.link_constant_strain[segment] == 0:
            data.node_directions[row, node, chain.SAMPLE1_DIRECTION] = dxi1
            data.node_directions[row, node, chain.SAMPLE2_DIRECTION] = dxi2

    @wp.kernel(enable_backward=False, module=module)
    def homogeneous_inertial_state_terms_kernel(data: SpatialInertialForceAndJVPData):
        """Evaluate each active joint or cell for every state.

        Args:
            data: Chain indices, joint and strain bases, and state inputs.

        Returns:
            None. Caches node transforms, local motion and strain samples.
        """
        state, slot = wp.tid()
        inertial_state_terms_at(data, state, data.chain[slot][0])

    @wp.kernel(enable_backward=False, module=module)
    def homogeneous_inertial_direction_terms_kernel(
        data: SpatialInertialForceAndJVPData,
    ):
        """Differentiate local terms at each active joint or cell.

        Args:
            data: Chain indices, cached state terms and direction rows.

        Returns:
            None. Stores twist, pose and local motion variations for the chain sweep.
        """
        row, slot = wp.tid()
        inertial_direction_terms_at(data, row, data.chain[slot][0])

    @wp.kernel(enable_backward=False, module=module)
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

    @wp.kernel(enable_backward=False, module=module)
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
        directions = chain.directions_per_state(data)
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
        if wp.static(not dense):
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
            if wp.static(dense):
                basis_index = item * width + local
                b1 = _load_spatial_vector(data.link_basis_z1, basis_index)
                if primal:
                    total += wp.dot(b1, data.projection[state, node, 0])
                dtotal += wp.dot(b1, data.projection_directions[row, node, 0])
                if varying:
                    b2 = _load_spatial_vector(data.link_basis_z2, basis_index)
                    if primal:
                        total += wp.dot(b2, data.projection[state, node, 1])
                    dtotal += wp.dot(b2, data.projection_directions[row, node, 1])
            else:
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

    return _BasisKernels(
        inertial_state_terms_at,
        inertial_direction_terms_at,
        homogeneous_inertial_state_terms_kernel,
        homogeneous_inertial_direction_terms_kernel,
        _single_terms_kernel,
        homogeneous_inertial_coordinates_kernel,
    )


(
    inertial_state_terms_at,
    inertial_direction_terms_at,
    homogeneous_inertial_state_terms_kernel,
    homogeneous_inertial_direction_terms_kernel,
    _single_terms_kernel,
    homogeneous_inertial_coordinates_kernel,
) = _basis_kernels(dense=False)


inertial_state_chain_at = chain.make_chain_sweep(
    planar=False, write_state=True, directional=False
)
inertial_direction_chain_at = chain.make_chain_sweep(
    planar=False, write_state=False, directional=True
)
_single_chain_at = chain.make_chain_sweep(
    planar=False, write_state=True, directional=True
)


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
    directions = chain.directions_per_state(data)
    state = row // directions
    omega = data.node_state[state, node, chain.OMEGA]
    domega = data.node_directions[row, node, chain.OMEGA_DIRECTION]
    value, tangent = project_wrench_and_direction(
        omega,
        domega,
        data.node_motion[state, node, chain.WRENCH],
        data.node_force_directions[row, node],
    )
    stride = data.num_cells[0] + 1
    segment = node // stride
    # Joints use their constant basis directly. For constant strain, both
    # samples coincide and the two bracket contributions cancel.
    if node % stride != 0:
        alpha = data.node_state[state, node, chain.SCALARS][0]
        if data.link_constant_strain[segment] == 0:
            chain.project_cell(data, state, row, node, value, tangent, alpha)
            return
        value = wp.float64(2.0) * alpha * value
        tangent = wp.float64(2.0) * alpha * tangent
    if row % directions == 0:
        data.projection[state, node, 0] = value
    data.projection_directions[row, node, 0] = tangent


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
    operands: SpatialCellOperands,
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
    joints, links = chain.coordinate_maps(operands, planar=False)
    floating = operands.floating
    nv = int(operands.num_velocities)
    nq = nv + int(floating)
    segments = int(operands.num_segments)
    cells = int(operands.num_cells)
    width = int(operands.max_dof)
    items = segments * cells
    nodes = segments * (cells + 1)
    data = SpatialInertialForceAndJVPData()
    data.floating = floating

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

    data.joint_local_to_global = indices(joints, 6 if floating else 0)
    data.joint_q_indices = (
        indices(joints, 7) if floating else data.joint_local_to_global
    )
    data.link_local_to_global = indices(links, 6 if floating else 0)
    data.joint_basis = array(
        np.reshape(operands.joint_basis, (segments * 6, width)), device
    )
    data.joint_reference = array(
        np.reshape(operands.joint_reference, (segments, 6)), device
    )
    dense = operands.link_basis_rows is None
    if dense:
        shape = (segments, cells, width, 6)
        if any(
            np.shape(b) != shape
            for b in (operands.link_basis_z1_values, operands.link_basis_z2_values)
        ):
            raise ValueError(f"Expected dense spatial basis samples with shape {shape}")
        basis_shape = (items * width, 6)
    else:
        data.link_basis_rows = array(operands.link_basis_rows, device)
        basis_shape = (items, width)
    data.link_basis_z1 = array(
        np.reshape(operands.link_basis_z1_values, basis_shape), device
    )
    data.link_basis_z2 = array(
        np.reshape(operands.link_basis_z2_values, basis_shape), device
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
    data.gravity = array(operands.gravity, device)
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

    chain.allocate_workspace(data, batch_size, rows, nodes, device, planar=False)
    active_nodes = chain.active_nodes(
        operands, data.weighted_inertias.shape[0] // segments
    )
    data.chain = wp.array(active_nodes, dtype=wp.vec2i, device=device)
    # With multiple directions a kernel boundary must publish state values
    # before the direction threads read them.
    kernels = _basis_kernels(dense=dense)
    if directions == 1 and device.is_cuda:
        sweeps = (
            (kernels.single, (batch_size, len(active_nodes))),
            (_single_chain_kernel, (batch_size, 1)),
        )
    else:
        sweeps = (
            (kernels.state, (batch_size, len(active_nodes))),
            (kernels.direction, (rows, len(active_nodes))),
            (homogeneous_inertial_state_chain_kernel, (batch_size, 1)),
            (homogeneous_inertial_direction_chain_kernel, (rows, 1)),
        )
    # A rigid floating link has no internal columns to gather or reduce.
    stages = sweeps
    if width:
        columns = (rows, data.link_local_to_global.size)
        stages = (
            (homogeneous_inertial_gather_kernel, columns),
            *sweeps,
            (homogeneous_inertial_projection_kernel, (rows, len(active_nodes))),
            (kernels.coordinates, columns),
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
