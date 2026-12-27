# ruff: noqa: UP018
"""Ordered SE(2) and SE(3) GVS sweeps for the inertial force and its JVP.

Both geometries store the same quantities at a node. Cell lengths and the
strain basis are fixed for these derivatives. Both chains can contain joint nodes
and omit massless terminal cells. Geometry is fixed when Warp
specializes the sweep, before any state or direction is evaluated.
"""

from typing import Any

import numpy as np
import warp as wp

from ....common.floating_base import _root_rotation
from ....common.magnus import _bracket, magnus_hessian_action, magnus_jacobian_action
from ....common.planar_inertia import planar_mass_action, planar_momentum_wrench
from ....common.se2 import _planar_spin, _rotate_planar_vector
from ....common.se3 import _ad_action, _transport_motion, _transport_wrench
from ....common.spatial import _rotate_spatial_vector, momentum_wrench
from ....common.spatial_inertia import spatial_mass_action
from .. import planar_motion, spatial_motion

wp.set_module_options({"enable_backward": False})

# Per-node quantities of the state: the twist with its rates, the local motion
# in the proximal frame and the Magnus samples with their rates.
STATE_FIELDS = 12
OMEGA = wp.constant(0)
OMEGA_DOT = wp.constant(1)
OMEGA_DDOT = wp.constant(2)
VELOCITY = wp.constant(3)
ACCELERATION = wp.constant(4)
SAMPLE1 = wp.constant(5)
SAMPLE2 = wp.constant(6)
SAMPLE_DOT1 = wp.constant(7)
SAMPLE_DOT2 = wp.constant(8)
SAMPLE_DDOT1 = wp.constant(9)
SAMPLE_DDOT2 = wp.constant(10)
# The Magnus half width and commutator coefficient, in the first two entries.
SCALARS = wp.constant(11)
# Per-node variations along one direction row.
DIRECTION_FIELDS = 6
OMEGA_DIRECTION = wp.constant(0)
POSE_DIRECTION = wp.constant(1)
VELOCITY_DIRECTION = wp.constant(2)
ACCELERATION_DIRECTION = wp.constant(3)
SAMPLE1_DIRECTION = wp.constant(4)
SAMPLE2_DIRECTION = wp.constant(5)
# Per-node wrenches of the state. The direction sweeps recompute the cheaper
# body motion in registers rather than loading it.
MOTION_FIELDS = 2
FORCE = wp.constant(0)
WRENCH = wp.constant(1)


@wp.func
def directions_per_state(data: Any) -> int:
    """Count the directions associated with each state.

    Args:
        data: Configuration rows and their consecutive direction rows.

    Returns:
        Number of seed rows per state.
    """
    return data.dq.shape[0] // data.q.shape[0]


@wp.func
def cell_directions(
    data: Any,
    state: int,
    node: int,
    dq1: Any,
    dq2: Any,
    dv1: Any,
    dv2: Any,
    da1: Any,
    da2: Any,
):
    """Differentiate a cell twist and its first two time derivatives.

    The fixed Gauss samples are affine in the coordinates. The factor of two
    accounts for varying both arguments of the quadratic rate term.

    Args:
        data: Cached samples, rates, accelerations and Magnus weights.
        state: Primal state index.
        node: Chain node for this cell.
        dq1: First strain variation.
        dq2: Second strain variation.
        dv1: First strain rate variation.
        dv2: Second strain rate variation.
        da1: First strain acceleration variation.
        da2: Second strain acceleration variation.

    Returns:
        Variations of the integrated twist, twist rate and twist acceleration.
    """
    xi1 = data.node_state[state, node, SAMPLE1]
    xi2 = data.node_state[state, node, SAMPLE2]
    v1 = data.node_state[state, node, SAMPLE_DOT1]
    v2 = data.node_state[state, node, SAMPLE_DOT2]
    a1 = data.node_state[state, node, SAMPLE_DDOT1]
    a2 = data.node_state[state, node, SAMPLE_DDOT2]
    alpha = data.node_state[state, node, SCALARS][0]
    weight = data.node_state[state, node, SCALARS][1]
    twist = magnus_jacobian_action(xi1, xi2, dq1, dq2, alpha, weight)
    rate = magnus_jacobian_action(
        xi1, xi2, dv1, dv2, alpha, weight
    ) + magnus_hessian_action(v1, v2, dq1, dq2, weight)
    acceleration = (
        magnus_jacobian_action(xi1, xi2, da1, da2, alpha, weight)
        + magnus_hessian_action(a1, a2, dq1, dq2, weight)
        + wp.float64(2.0) * magnus_hessian_action(v1, v2, dv1, dv2, weight)
    )
    return twist, rate, acceleration


@wp.func
def _dual_bracket(x: wp.vec3d, wrench: wp.vec3d):
    """Apply the negative transpose of the planar Lie bracket.

    Args:
        x: Planar strain or its variation.
        wrench: Planar moment and force.

    Returns:
        Planar wrench in the dual of the strain space.
    """
    return planar_momentum_wrench(x, wrench)


@wp.func
def _dual_bracket(x: wp.spatial_vectord, wrench: wp.spatial_vectord):  # noqa: F811
    """Apply the negative transpose of the spatial Lie bracket.

    Args:
        x: Spatial strain or its variation.
        wrench: Spatial moment and force.

    Returns:
        Spatial wrench in the dual of the strain space.
    """
    return momentum_wrench(x, wrench)


def make_chain_sweep(
    *, planar: bool, write_state: bool, directional: bool
) -> wp.Function:
    """Specialize the ordered cell sweep for values, directions or both.

    Args:
        planar: Use SE(2) transforms and three-component vectors.
        write_state: Compute and store the state wrenches. Only one thread
            per state may write them.
        directional: Propagate the variation of each motion and wrench.

    Returns:
        A Warp function for one state or direction row. Separate direction
        sweeps recompute body motion in registers and read shared wrenches.
    """

    vector = wp.vec3d if planar else wp.spatial_vectord
    mass_action = planar_mass_action if planar else spatial_mass_action
    convective = planar_momentum_wrench if planar else momentum_wrench

    @wp.func
    def sweep(data: Any, row: int, unused: int):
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
        if wp.static(planar):
            nodes = data.lengths.shape[0]
        else:
            nodes = data.chain.shape[0]
        state = row
        if wp.static(directional and not write_state):
            state = row // directions_per_state(data)
        velocity = vector()
        acceleration = vector()
        velocity_direction = vector()
        acceleration_direction = vector()
        if wp.static(planar):
            velocity, acceleration = planar_motion.root_state(data, state)
            if wp.static(directional):
                velocity_direction, acceleration_direction = (
                    planar_motion.root_state_direction(
                        data, state, row, velocity, acceleration
                    )
                )
        else:
            rotation = wp.mat33d()
            angle = vector()
            if data.floating:
                rotation = _root_rotation(data.q, state)
                velocity, rotated, bias = spatial_motion.root_state(
                    data, state, rotation
                )
                acceleration = rotated + bias
                if wp.static(directional):
                    angle, velocity_direction, acceleration_direction = (
                        spatial_motion.root_state_direction(
                            data, state, row, rotation, velocity, rotated
                        )
                    )
            else:
                for index in range(6):
                    acceleration[index] = -data.gravity[index]

        for slot in range(nodes):
            if wp.static(planar):
                node = slot
                transform = data.node_transform[state, node]
            else:
                node = data.chain[slot][0]
                inverse = data.node_rotation[state, node]
                translation = data.node_translation[state, node]
            r = data.node_state[state, node, VELOCITY]
            rho = data.node_state[state, node, ACCELERATION]
            entry_velocity = velocity + r
            entry_acceleration = acceleration + rho + _bracket(velocity, r)
            if wp.static(directional):
                p = data.node_directions[row, node, POSE_DIRECTION]
                dr = data.node_directions[row, node, VELOCITY_DIRECTION]
                entry_velocity_direction = (
                    velocity_direction + dr - _bracket(p, entry_velocity)
                )
                entry_acceleration_direction = (
                    acceleration_direction
                    + data.node_directions[row, node, ACCELERATION_DIRECTION]
                    + _bracket(velocity_direction, r)
                    + _bracket(velocity, dr)
                    - _bracket(p, entry_acceleration)
                )
                if wp.static(planar):
                    velocity_direction = transform * entry_velocity_direction
                    acceleration_direction = transform * entry_acceleration_direction
                else:
                    velocity_direction = _transport_motion(
                        inverse, translation, entry_velocity_direction
                    )
                    acceleration_direction = _transport_motion(
                        inverse, translation, entry_acceleration_direction
                    )
            if wp.static(planar):
                velocity = transform * entry_velocity
                acceleration = transform * entry_acceleration
            else:
                velocity = _transport_motion(inverse, translation, entry_velocity)
                acceleration = _transport_motion(
                    inverse, translation, entry_acceleration
                )
            force = vector()
            force_direction = vector()
            if wp.static(planar):
                item = slot
            else:
                item = data.chain[slot][1]
            if item >= 0:
                masses = data.weighted_inertias
                momentum = mass_action(masses, item, velocity)
                if wp.static(write_state):
                    force = mass_action(masses, item, acceleration) + convective(
                        velocity, momentum
                    )
                if wp.static(directional):
                    force_direction = (
                        mass_action(masses, item, acceleration_direction)
                        + convective(velocity_direction, momentum)
                        + convective(
                            velocity,
                            mass_action(masses, item, velocity_direction),
                        )
                    )
            if wp.static(write_state):
                data.node_motion[state, node, FORCE] = force
            if wp.static(directional):
                data.node_force_directions[row, node] = force_direction

        wrench = vector()
        wrench_direction = vector()
        for offset in range(nodes):
            if wp.static(planar):
                node = nodes - 1 - offset
                transform = data.node_transform[state, node]
            else:
                node = data.chain[nodes - 1 - offset][0]
                inverse = data.node_rotation[state, node]
                translation = data.node_translation[state, node]
            if wp.static(write_state):
                total = wrench + data.node_motion[state, node, FORCE]
                if wp.static(planar):
                    wrench = wp.transpose(transform) * total
                else:
                    wrench = _transport_wrench(inverse, translation, total)
                data.node_motion[state, node, WRENCH] = wrench
            else:
                wrench = data.node_motion[state, node, WRENCH]
            if wp.static(directional):
                # convective(p, W) = -ad(p).T W.
                dtotal = wrench_direction + data.node_force_directions[row, node]
                if wp.static(planar):
                    transported = wp.transpose(transform) * dtotal
                else:
                    transported = _transport_wrench(inverse, translation, dtotal)
                wrench_direction = transported + convective(
                    data.node_directions[row, node, POSE_DIRECTION], wrench
                )
                data.node_force_directions[row, node] = wrench_direction
        if data.floating:
            if wp.static(write_state):
                data.root_wrench[state] = wrench
                if wp.static(planar):
                    world = _rotate_planar_vector(data.q[state, 0], wrench)
                else:
                    world = _rotate_spatial_vector(wp.transpose(rotation), wrench)
                for k in range(wp.static(3 if planar else 6)):
                    data.force[state, k] = world[k]
            if wp.static(directional):
                root = data.root_wrench[state]
                if wp.static(planar):
                    world_direction = _rotate_planar_vector(
                        data.q[state, 0],
                        wrench_direction + _planar_spin(data.dq[row, 0], root),
                    )
                else:
                    world_direction = _rotate_spatial_vector(
                        wp.transpose(rotation),
                        wrench_direction + _ad_action(angle, root),
                    )
                for k in range(wp.static(3 if planar else 6)):
                    data.force_jvp[row, k] = world_direction[k]

    return sweep


def coordinate_maps(operands, *, planar):
    """Check the internal column maps before either geometry applies base offsets.

    Args:
        operands: Planar or spatial segment data.
        planar: Whether the floating base contributes three velocities.

    Returns:
        Padded joint and link indices with one writer per internal coordinate.
    """
    segments, width = operands.num_segments, operands.max_dof
    internal = operands.num_internal_dofs
    if min(segments, operands.num_cells) < 1 or min(width, internal) < 0:
        raise ValueError("Invalid segment, cell or coordinate count")
    base = (3 if planar else 6) if operands.floating else 0
    if operands.num_velocities != internal + base:
        raise ValueError(
            "Velocity count does not match the base and internal coordinates"
        )
    joints = np.asarray(operands.joint_local_to_global)
    links = np.asarray(operands.link_local_to_global)
    for mapping in (joints, links):
        if mapping.shape != (segments, width) or mapping.dtype.kind not in "iu":
            raise ValueError(
                "Expected integer joint and link maps of shape (segments, max_dof)"
            )
    indices = np.stack((joints, links), axis=1)
    if (indices < -1).any() or not np.array_equal(
        np.sort(indices[indices >= 0]), np.arange(internal)
    ):
        raise ValueError(
            "Joint and link maps must cover each internal coordinate exactly once"
        )
    return joints, links


def active_nodes(operands, mass_points):
    """Map each active joint or cell to its workspace and inertia rows.

    Args:
        operands: Planar or spatial cell data with internal joint indices.
        mass_points: Number of cell exits carrying inertia per segment.

    Returns:
        Ordered pairs of node and inertia indices. A negative inertia index
        denotes pure transport. Skip identity joints and the massless tail.
    """
    segments, cells = operands.num_segments, operands.num_cells
    if not 0 <= mass_points <= cells:
        raise ValueError("Inertia rows must correspond to cell exits")
    joints = (np.asarray(operands.joint_local_to_global) >= 0).any(axis=1) | (
        np.asarray(operands.joint_reference).reshape(segments, -1) != 0
    ).any(axis=1)
    nodes = []
    for segment, active in enumerate(joints):
        joint = segment * (cells + 1)
        if active:
            nodes.append((joint, -1))
        for cell in range(mass_points if segment == segments - 1 else cells):
            item = segment * mass_points + cell if cell < mass_points else -1
            nodes.append((joint + cell + 1, item))
    return nodes


def allocate_workspace(data, batch_size, rows, nodes, device, *, planar):
    """Allocate one private set of node arrays for a prepared chain.

    Args:
        data: Descriptor with the geometry and base already bound.
        batch_size: Number of states.
        rows: Total direction rows.
        nodes: Number of nodes including joint slots.
        device: Warp launch device.
        planar: Store SE(2) operators and three-component vectors.

    Returns:
        None. Attaches the transforms, motion, projections and variations to data.
    """
    vector = wp.vec3d if planar else wp.spatial_vectord

    def workspace(shape, dtype=vector):
        """Allocate scratch storage for one chain field.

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

    if data.floating:
        data.root_wrench = wp.empty(batch_size, dtype=vector, device=device)
    if planar:
        data.node_transform = workspace((batch_size, nodes), wp.mat33d)
        data.node_jacobian = workspace((batch_size, nodes), wp.mat33d)
    else:
        data.node_rotation = workspace((batch_size, nodes), wp.mat33d)
        data.node_translation = workspace((batch_size, nodes), wp.vec3d)
    data.node_state = workspace((batch_size, nodes, STATE_FIELDS))
    data.projection = workspace((batch_size, nodes, 2))
    data.node_motion = workspace((batch_size, nodes, MOTION_FIELDS))
    data.node_directions = workspace((rows, nodes, DIRECTION_FIELDS))
    data.projection_directions = workspace((rows, nodes, 2))
    data.node_force_directions = workspace((rows, nodes))


@wp.func
def store_node_state(
    data: Any,
    state: int,
    node: int,
    omega: Any,
    omega_dot: Any,
    omega_ddot: Any,
    velocity: Any,
    acceleration: Any,
    xi1: Any,
    xi2: Any,
    xi_dot1: Any,
    xi_dot2: Any,
    xi_ddot1: Any,
    xi_ddot2: Any,
):
    """Cache one node for the motion sweep and all its directions.

    Args:
        data: Workspace for the ordered chain.
        state: Index of the primal state.
        node: Joint or cell index in the chain.
        omega: Integrated twist.
        omega_dot: First time derivative of the twist.
        omega_ddot: Second time derivative of the twist.
        velocity: Local velocity in the entrance frame.
        acceleration: Local acceleration in the entrance frame.
        xi1: First strain sample, zero for a joint.
        xi2: Second strain sample, zero for a joint.
        xi_dot1: First strain rate.
        xi_dot2: Second strain rate.
        xi_ddot1: First strain acceleration.
        xi_ddot2: Second strain acceleration.

    Returns:
        None. Stores the local motion and sample data in the node workspace.
    """
    data.node_state[state, node, OMEGA] = omega
    data.node_state[state, node, OMEGA_DOT] = omega_dot
    data.node_state[state, node, OMEGA_DDOT] = omega_ddot
    data.node_state[state, node, VELOCITY] = velocity
    data.node_state[state, node, ACCELERATION] = acceleration
    data.node_state[state, node, SAMPLE1] = xi1
    data.node_state[state, node, SAMPLE2] = xi2
    data.node_state[state, node, SAMPLE_DOT1] = xi_dot1
    data.node_state[state, node, SAMPLE_DOT2] = xi_dot2
    data.node_state[state, node, SAMPLE_DDOT1] = xi_ddot1
    data.node_state[state, node, SAMPLE_DDOT2] = xi_ddot2


@wp.func
def project_cell(
    data: Any,
    state: int,
    row: int,
    node: int,
    value: Any,
    tangent: Any,
    alpha: wp.float64,
):
    """Apply both blocks of the transposed Magnus Jacobian and their variations.

    Args:
        data: Sample values, directions and projection workspace.
        state: Index of the primal state.
        row: Direction row associated with the state.
        node: Cell index in the chain.
        value: Wrench after the transposed left Jacobian.
        tangent: Variation of that wrench.
        alpha: Half the physical cell length.

    Returns:
        None. Stores both sample projections and variations. Only the first
        direction writes the primal values.
    """
    weight = data.node_state[state, node, SCALARS][1]
    xi1 = data.node_state[state, node, SAMPLE1]
    xi2 = data.node_state[state, node, SAMPLE2]
    dxi1 = data.node_directions[row, node, SAMPLE1_DIRECTION]
    dxi2 = data.node_directions[row, node, SAMPLE2_DIRECTION]
    if row % directions_per_state(data) == 0:
        data.projection[state, node, 0] = alpha * value + weight * _dual_bracket(
            xi2, value
        )
        data.projection[state, node, 1] = alpha * value - weight * _dual_bracket(
            xi1, value
        )
    data.projection_directions[row, node, 0] = alpha * tangent + weight * (
        _dual_bracket(xi2, tangent) + _dual_bracket(dxi2, value)
    )
    data.projection_directions[row, node, 1] = alpha * tangent - weight * (
        _dual_bracket(xi1, tangent) + _dual_bracket(dxi1, value)
    )
